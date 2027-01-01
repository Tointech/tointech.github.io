---
title: Semi-Supervised Learning
updated: 2027-01-01
order: 3
tags: [limited-labels, semi-supervised]
aliases: [Semi-Supervised, Pseudo-Labeling, Self-Training, Consistency Regularization, FixMatch]
---
> **Why it matters.** Often a few hundred examples are labelled and a million are not: transcribed speech versus hours of raw audio, a few tagged product photos versus the whole catalogue, a handful of rated reviews versus the whole site. Semi-supervised learning uses the unlabelled pile to shape the decision boundary, and the best methods reach nearly fully supervised accuracy with a few percent of the labels. Knowing when it helps, and how to evaluate it honestly, matters as much as the methods.

**Builds on:** [[Transfer Learning]] · [[Self-Supervised Learning]] · [[Entropy]] · [[k-Means Clustering]] · [[k-Nearest Neighbors]] · [[Regularization]] · [[Train, Validation and Test Sets]]<br>**Leads to:** [[Weak Supervision]] · [[Multiple Instance Learning]] · [[Experiments and Statistics]] · [[Graph Neural Networks]]
{: .nb-path}

## A few labels, many unlabelled examples
The setup: a labelled set $$D_l = \{(x_i, y_i)\}_{i=1}^{n_l}$$ and an unlabelled set $$D_u = \{u_j\}_{j=1}^{n_u}$$ from the same distribution, with $$n_u \gg n_l$$. A standard benchmark is CIFAR-10 (60,000 small photos in 10 classes) where only 250 training images, 25 per class, keep their labels and the other 49,750 are treated as unlabelled. A plain classifier trained on 250 images reaches poor accuracy; FixMatch, described below, reported about 95% with those 250 labels, close to the fully supervised result.

How can examples without labels say anything about labels? Look at Figure 1. Two labelled points, one per class, and 138 unlabelled ones. From the labels alone the most sensible boundary is the perpendicular bisector of the two points (a 1-nearest-neighbour classifier, [[k-Nearest Neighbors]]). It cuts both crescents and misclassifies 22 of the 138 unlabelled points. But the unlabelled points draw the shape of the data: two crescents with a gap between them. A boundary through the gap, which is what label propagation (below) finds, classifies all of them correctly.

<figure class="nb-fig">
<svg viewBox="0 0 520 350" width="520" role="img" aria-label="Two moons: two labelled points, many unlabelled points, the boundary from labels alone cuts both moons while the boundary after label propagation follows the gap">
<g class="fm cm">
<circle cx="221" cy="81" r="3"/>
<circle cx="334" cy="166" r="3"/>
<circle cx="360" cy="178" r="3"/>
<circle cx="198" cy="88" r="3"/>
<circle cx="104" cy="122" r="3"/>
<circle cx="253" cy="81" r="3"/>
<circle cx="146" cy="82" r="3"/>
<circle cx="299" cy="87" r="3"/>
<circle cx="459" cy="178" r="3"/>
<circle cx="455" cy="175" r="3"/>
<circle cx="215" cy="186" r="3"/>
<circle cx="258" cy="218" r="3"/>
<circle cx="435" cy="210" r="3"/>
<circle cx="457" cy="145" r="3"/>
<circle cx="174" cy="83" r="3"/>
<circle cx="351" cy="163" r="3"/>
<circle cx="410" cy="245" r="3"/>
<circle cx="144" cy="101" r="3"/>
<circle cx="454" cy="179" r="3"/>
<circle cx="432" cy="195" r="3"/>
<circle cx="305" cy="128" r="3"/>
<circle cx="86" cy="128" r="3"/>
<circle cx="206" cy="145" r="3"/>
<circle cx="331" cy="143" r="3"/>
<circle cx="69" cy="169" r="3"/>
<circle cx="101" cy="199" r="3"/>
<circle cx="365" cy="251" r="3"/>
<circle cx="311" cy="277" r="3"/>
<circle cx="80" cy="195" r="3"/>
<circle cx="163" cy="60" r="3"/>
<circle cx="253" cy="94" r="3"/>
<circle cx="394" cy="228" r="3"/>
<circle cx="454" cy="237" r="3"/>
<circle cx="261" cy="98" r="3"/>
<circle cx="306" cy="112" r="3"/>
<circle cx="88" cy="141" r="3"/>
<circle cx="161" cy="92" r="3"/>
<circle cx="290" cy="99" r="3"/>
<circle cx="209" cy="219" r="3"/>
<circle cx="266" cy="224" r="3"/>
<circle cx="381" cy="243" r="3"/>
<circle cx="263" cy="244" r="3"/>
<circle cx="449" cy="181" r="3"/>
<circle cx="217" cy="56" r="3"/>
<circle cx="217" cy="175" r="3"/>
<circle cx="301" cy="107" r="3"/>
<circle cx="359" cy="246" r="3"/>
<circle cx="214" cy="132" r="3"/>
<circle cx="318" cy="173" r="3"/>
<circle cx="313" cy="136" r="3"/>
<circle cx="230" cy="216" r="3"/>
<circle cx="322" cy="257" r="3"/>
<circle cx="313" cy="138" r="3"/>
<circle cx="436" cy="221" r="3"/>
<circle cx="327" cy="141" r="3"/>
<circle cx="218" cy="137" r="3"/>
<circle cx="404" cy="235" r="3"/>
<circle cx="237" cy="199" r="3"/>
<circle cx="124" cy="78" r="3"/>
<circle cx="216" cy="187" r="3"/>
<circle cx="327" cy="142" r="3"/>
<circle cx="292" cy="248" r="3"/>
<circle cx="252" cy="215" r="3"/>
<circle cx="414" cy="238" r="3"/>
<circle cx="183" cy="71" r="3"/>
<circle cx="413" cy="233" r="3"/>
<circle cx="460" cy="152" r="3"/>
<circle cx="431" cy="218" r="3"/>
<circle cx="105" cy="140" r="3"/>
<circle cx="390" cy="249" r="3"/>
<circle cx="166" cy="80" r="3"/>
<circle cx="210" cy="65" r="3"/>
<circle cx="349" cy="243" r="3"/>
<circle cx="447" cy="188" r="3"/>
<circle cx="134" cy="103" r="3"/>
<circle cx="446" cy="185" r="3"/>
<circle cx="76" cy="149" r="3"/>
<circle cx="371" cy="234" r="3"/>
<circle cx="237" cy="74" r="3"/>
<circle cx="281" cy="249" r="3"/>
<circle cx="299" cy="109" r="3"/>
<circle cx="101" cy="132" r="3"/>
<circle cx="217" cy="177" r="3"/>
<circle cx="328" cy="247" r="3"/>
<circle cx="254" cy="223" r="3"/>
<circle cx="238" cy="72" r="3"/>
<circle cx="220" cy="198" r="3"/>
<circle cx="324" cy="114" r="3"/>
<circle cx="201" cy="155" r="3"/>
<circle cx="219" cy="228" r="3"/>
<circle cx="445" cy="220" r="3"/>
<circle cx="409" cy="229" r="3"/>
<circle cx="137" cy="71" r="3"/>
<circle cx="297" cy="255" r="3"/>
<circle cx="215" cy="141" r="3"/>
<circle cx="290" cy="257" r="3"/>
<circle cx="104" cy="111" r="3"/>
<circle cx="354" cy="256" r="3"/>
<circle cx="80" cy="172" r="3"/>
<circle cx="282" cy="85" r="3"/>
<circle cx="92" cy="195" r="3"/>
<circle cx="466" cy="140" r="3"/>
<circle cx="103" cy="146" r="3"/>
<circle cx="243" cy="86" r="3"/>
<circle cx="230" cy="194" r="3"/>
<circle cx="462" cy="144" r="3"/>
<circle cx="133" cy="104" r="3"/>
<circle cx="285" cy="266" r="3"/>
<circle cx="278" cy="97" r="3"/>
<circle cx="214" cy="70" r="3"/>
<circle cx="132" cy="97" r="3"/>
<circle cx="219" cy="196" r="3"/>
<circle cx="216" cy="65" r="3"/>
<circle cx="169" cy="72" r="3"/>
<circle cx="322" cy="159" r="3"/>
<circle cx="76" cy="156" r="3"/>
<circle cx="277" cy="63" r="3"/>
<circle cx="471" cy="123" r="3"/>
<circle cx="230" cy="66" r="3"/>
<circle cx="282" cy="254" r="3"/>
<circle cx="355" cy="267" r="3"/>
<circle cx="318" cy="272" r="3"/>
<circle cx="81" cy="191" r="3"/>
<circle cx="246" cy="237" r="3"/>
<circle cx="129" cy="82" r="3"/>
<circle cx="339" cy="191" r="3"/>
<circle cx="83" cy="141" r="3"/>
<circle cx="342" cy="167" r="3"/>
<circle cx="90" cy="185" r="3"/>
<circle cx="233" cy="196" r="3"/>
<circle cx="242" cy="81" r="3"/>
<circle cx="279" cy="257" r="3"/>
<circle cx="417" cy="240" r="3"/>
<circle cx="351" cy="268" r="3"/>
<circle cx="291" cy="80" r="3"/>
<circle cx="330" cy="203" r="3"/>
<circle cx="449" cy="178" r="3"/>
<circle cx="340" cy="256" r="3"/>
</g>
<line class="c2 thick dash" x1="49.8" y1="304.2" x2="474.3" y2="26.3"/>
<path class="c3 thick" d="M404.8,20.0 L403.9,26.9 L403.2,33.8 L402.5,40.8 L401.9,47.7 L401.3,54.6 L400.7,61.6 L400.0,68.5 L399.3,75.4 L398.6,82.4 L397.9,89.3 L397.3,96.2 L397.0,103.2 L397.1,110.2 L397.6,117.1 L398.3,124.0 L399.0,131.0 L399.6,137.9 L399.8,144.9 L399.6,151.8 L399.0,158.7 L397.9,165.6 L396.4,172.4 L394.1,179.0 L390.9,185.1 L386.5,190.6 L381.3,195.2 L375.7,199.3 L369.8,203.0 L363.7,206.4 L357.5,209.6 L351.2,212.4 L344.6,214.9 L337.9,216.8 L331.1,218.0 L324.1,218.2 L317.3,217.3 L310.7,214.9 L304.9,211.2 L299.8,206.4 L295.4,201.0 L291.4,195.3 L287.5,189.6 L283.6,183.8 L279.7,178.0 L276.0,172.1 L272.3,166.2 L268.8,160.2 L265.5,154.1 L262.2,147.9 L258.8,141.8 L254.9,136.1 L250.4,130.8 L245.4,125.9 L240.0,121.5 L234.2,117.6 L228.1,114.4 L221.5,112.0 L214.7,110.7 L207.7,110.6 L200.9,111.6 L194.2,113.7 L188.0,116.7 L182.1,120.5 L176.8,125.0 L171.8,129.9 L167.3,135.1 L163.0,140.7 L159.3,146.5 L156.2,152.8 L154.1,159.4 L152.8,166.2 L152.3,173.2 L152.7,180.1 L153.4,187.1 L154.0,194.0 L154.2,201.0 L153.9,207.9 L153.2,214.8 L152.3,221.7 L151.1,228.6 L149.9,235.5 L148.6,242.3 L147.3,249.1 L145.9,256.0 L144.5,262.8 L143.1,269.6 L141.7,276.4 L140.3,283.3 L138.9,290.1 L137.4,296.9 L136.0,303.7 L134.5,310.5"/>
<circle class="f1" cx="203.0" cy="68.8" r="7"/>
<circle class="f2" cx="326.9" cy="258.0" r="7"/>
<text class="t" x="215.0" y="60.8">labelled: class A</text>
<text class="t" x="338.9" y="276.0">labelled: class B</text>
<line class="c2 thick dash" x1="300" y1="318" x2="330" y2="318"/><text class="ts" x="336" y="322">boundary from the 2 labels only</text>
<line class="c3 thick" x1="300" y1="338" x2="330" y2="338"/><text class="ts" x="336" y="342">boundary after label propagation</text>
<circle class="fm cm" cx="30" cy="330" r="3"/><text class="ts" x="40" y="334">unlabelled point</text>
</svg>
<figcaption>Figure 1. Two moons, 140 points (scikit-learn make_moons, noise 0.08), two of them labelled. The dashed line uses the labels alone and misclassifies 22 points. The green curve is the boundary after label propagation on an 8-nearest-neighbour graph of all points: it follows the low-density gap and gets every point right.</figcaption>
</figure>

## When unlabelled data can help
The picture works because of an assumption: that the classes follow the structure of $$p(x)$$. The literature names three versions of it.

- **Smoothness.** If two points are close in a high-density region, their labels are likely the same. Closeness is measured along the data, not straight through empty space: the tip of the lower moon is close in Euclidean distance to the upper moon, but no chain of nearby points connects them.
- **Cluster assumption, or low-density separation.** Points in the same cluster tend to share a label; equivalently, the decision boundary should pass through regions where $$p(x)$$ is low. In Figure 1 the gap between the moons is the only low-density path.
- **Manifold assumption.** High-dimensional data, such as photos with 150,000 pixel values, lie near a low-dimensional manifold, and the label varies smoothly along it. Unlabelled points let us estimate the manifold, so distances along it can replace distances in pixel space.

Under the cluster assumption the ideal is simple: find the clusters without labels ([[k-Means Clustering]]), then one label per cluster names the whole cluster.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kmeans" data-config='{"k":4}'></div>
<figcaption>Try it: k-means finds the four groups without any labels. If the cluster assumption holds, labelling one point per cluster is enough to label everything; if a class boundary ran through the middle of a blob, no amount of unlabelled data would reveal it.</figcaption>
</figure>

### When it cannot help
Unlabelled data only tell us which inputs are common, $$p(x)$$. They help only if that says something about the labels, $$p(y \mid x)$$.

**Two cases on a line.** Inputs are numbers from 0 to 10, and the class changes somewhere in between.

- The unlabelled points form two groups, one around 2 and one around 8, with nothing near 5. The class probably changes in the gap, so the unlabelled points tell us where to put the boundary.
- The unlabelled points are spread evenly from 0 to 10, and the class changes at 7. A million such points look the same whether the change is at 3, 5 or 7. They say nothing about the boundary; only labels can.

So semi-supervised learning needs a **link** between $$p(x)$$ and $$p(y \mid x)$$. Every method below builds one in, through clusters, graphs or consistency.

**A wrong link hurts.** If a class boundary runs through a dense region, a method that pushes the boundary into low-density regions moves it to the wrong place, and the result can be worse than with the labels alone. In practice, unlabelled data often contain classes absent from the labelled set, or a different class balance. Both weaken or break the assumptions, and published gains often shrink in that realistic setting.

**A rule of thumb from causality** (Schölkopf et al. 2012). Ask which causes which:

- The label causes the input: the object in the photo causes its pixels. Then $$p(x)$$ is a mixture of one distribution per class, and its shape reveals the classes.
- The input causes the label: predicting an outcome from its causes. Then $$p(x)$$ is often independent of the mechanism $$p(y \mid x)$$, and semi-supervised learning has little to offer.

**The same point as a calculation.** This part uses [[Bayes' Theorem]]. Suppose the model has parameters $$\theta$$ for $$p(y \mid x, \theta)$$ and separate parameters $$\mu$$ for $$p(x \mid \mu)$$, and that before seeing data the two are independent: $$p(\theta, \mu) = p(\theta)\, p(\mu)$$. After seeing both datasets,

$$
p(\theta, \mu \mid D_l, D_u) \propto p(\theta)\, p(\mu) \prod_{i=1}^{n_l} p(y_i \mid x_i, \theta)\, p(x_i \mid \mu) \prod_{j=1}^{n_u} p(u_j \mid \mu)
$$

$$
= \Big[ p(\theta) \prod_{i} p(y_i \mid x_i, \theta) \Big] \cdot \Big[ p(\mu) \prod_{i} p(x_i \mid \mu) \prod_{j} p(u_j \mid \mu) \Big] .
$$

The first bracket holds everything we learn about $$\theta$$, and it contains only the labelled data. The unlabelled set $$D_u$$ appears only in the second bracket, which is about $$\mu$$. Without a link between $$\theta$$ and $$\mu$$, unlabelled data change nothing about the classifier.

## Entropy minimization
The cluster assumption says the boundary should avoid dense regions. Equivalently, the classifier should be **confident** on unlabelled points: a point near the boundary gets an uncertain prediction. Grandvalet and Bengio (2004) turned this into a loss. With $$p_\theta(\cdot \mid u)$$ the predicted class distribution over $$C$$ classes,

$$
\mathcal{L} = \frac{1}{n_l} \sum_{i=1}^{n_l} \ell_{\text{CE}}\big(y_i, p_\theta(\cdot \mid x_i)\big) + \lambda\, \frac{1}{n_u} \sum_{j=1}^{n_u} H\big(p_\theta(\cdot \mid u_j)\big), \qquad H(p) = -\sum_{c=1}^{C} p_c \log p_c .
$$

The [[Entropy]] term is 0 for a one-hot prediction and $$\log C$$ for a uniform one. Minimizing it pushes every unlabelled point away from the boundary, so the boundary moves to where there are no points. The same idea underlies transductive SVMs, which maximize the margin over the unlabelled points too ([[Support Vector Machines]]). The risk is plain: entropy can also be minimized by being confidently wrong, and a flexible network can make every unlabelled prediction confident early in training, locking in its first guesses. Entropy minimization is rarely used alone today, but it reappears inside pseudo-labelling and the sharpening step of MixMatch.

## Pseudo-labelling and self-training
The simplest method of all, and one of the oldest: train on the labelled data, predict the unlabelled data, treat confident predictions as labels, retrain, repeat. In its modern deep form (**pseudo-labelling**, Lee 2013) this happens on the fly: in each batch, for each unlabelled example the current model's most likely class $$\hat y_j = \arg\max_c p_\theta(c \mid u_j)$$ becomes a target if the model is confident enough,

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j=1}^{n_u} \mathbb{1}\big[\max_c p_\theta(c \mid u_j) \ge \tau\big]\; \ell_{\text{CE}}\big(\hat y_j, p_\theta(\cdot \mid u_j)\big) .
$$

Lee's original version had no threshold: it used every unlabelled example and raised the weight of $$\mathcal{L}_u$$ slowly from zero. The confidence threshold was added in later work and is now standard. Training on a hard label equal to the model's own argmax lowers the entropy of that prediction, so pseudo-labelling is a form of entropy minimization; with the threshold it acts only on confident points.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-unlabelled-losses.png" alt="Three bell-shaped curves of loss on an unlabelled example, from 0 to 0.7, against the logit of a binary classifier from -8 to 8. All three peak at 0.69 at logit 0. Entropy minimization (blue) is the widest and smooth at the top; self-training (red) has a sharp cusp at 0 and falls fastest; the sharpened target with T = 1/2 (green) lies between them, smooth at the top." width="480" loading="lazy">
<figcaption>Figure 2. The loss that three methods put on one unlabelled example of a binary classifier, against its logit (0 is the decision boundary). All three are largest, log 2 ≈ 0.69, on the boundary and vanish as the prediction becomes confident in either direction, so each pushes unlabelled points away from the boundary. Entropy minimization (blue) reaches furthest; self-training on the model's own hard label, here without a threshold (red), has a cusp at 0 and acts mostly near the boundary; a target sharpened with temperature ½, as in MixMatch (green), lies in between.
<span class="nb-credit">Source: Kevin P. Murphy (2022), <a href="https://probml.github.io/pml-book/book1.html">Probabilistic Machine Learning: An Introduction</a>, Fig. 19.9. Figure file MIT licence (probml/pml-book).</span></figcaption>
</figure>

The central failure mode is **confirmation bias**. A wrong pseudo-label is trained on as if it were right, which makes the model more confident in the error, which keeps the pseudo-label in place in the next round. Errors also spread: a wrong label near a cluster's edge pulls its neighbours along. The defences all limit how much the model can believe itself:

- a high **confidence threshold** $$\tau$$, so only predictions likely to be right are used (at the cost of ignoring hard examples);
- **class-balanced selection**, taking the top-confident examples per class so that easy classes do not take over;
- re-generating pseudo-labels from a **separate** or **averaged model** (a teacher) rather than the one being trained;
- **noise and augmentation** on the student's input, so it cannot just copy the teacher, which is the key ingredient of FixMatch and Noisy Student below.

Confidence must also be meaningful: overconfident networks pass the threshold with wrong answers, which is one reason [[Calibration and Uncertainty|calibration]] matters here.

## Consistency regularization
A different way to use unlabelled data: the prediction should not change under perturbations that do not change the label. Add noise, dropout or augmentation to an unlabelled example twice; the two predictions should agree. This uses no labels and enforces smoothness: the function must be flat along the directions the perturbations explore, which, for good augmentations, are directions along the data manifold.

### The Π-model
The Π-model (Laine and Aila 2017; Sajjadi et al. 2016 proposed the same idea) passes each unlabelled example through the network twice with different random augmentation and dropout, $$\tilde u, \tilde u'$$, and penalizes the squared difference of the predicted distributions:

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j} \big\lVert p_\theta(\cdot \mid \tilde u_j) - p_\theta(\cdot \mid \tilde u'_j) \big\rVert^2 .
$$

The weight of this term is ramped up from zero over the first part of training, because early predictions are meaningless and enforcing agreement between them only spreads noise. Both branches are the same changing network, so the targets are noisy.

### Mean Teacher
Mean Teacher (Tarvainen and Valpola 2017) makes the target more stable by computing it with a **teacher** whose weights are an exponential moving average of the student's:

$$
\theta'_t = \alpha\, \theta'_{t-1} + (1 - \alpha)\, \theta_t ,
$$

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j} \big\lVert p_\theta(\cdot \mid \tilde u_j) - p_{\theta'}(\cdot \mid \tilde u'_j) \big\rVert^2 ,
$$

with $$\alpha$$ between 0.99 and 0.999. Unrolling the recursion shows the teacher is a weighted average of past students with weights $$(1-\alpha)\alpha^k$$, an average over roughly $$1/(1-\alpha)$$ steps (the derivation is in [[Self-Supervised Learning]], where BYOL and DINO use the same update). An average of weights along the trajectory is usually more accurate than the latest weights, and it changes slowly, so the student gets better and steadier targets. Virtual adversarial training (VAT) uses the same consistency idea with the worst-case small perturbation instead of a random one.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-mean-teacher.png" alt="Diagram. A labelled input image of a house number 3 goes into two networks drawn as stacks of layers: an orange student model with parameters theta and noise eta, and a blue teacher model with parameters theta prime and noise eta prime. An arrow labelled exponential moving average goes from theta to theta prime. Each network outputs a bar chart of class probabilities, both peaking at 3. A classification cost links the student's output to the one-hot label 3 on the left; a consistency cost links the student's and the teacher's outputs." width="640" loading="lazy">
<figcaption>Figure 3. Mean Teacher on one labelled example. The same input passes through the student (orange) and the teacher (blue), each with its own noise η, η′. The student is trained on two costs: classification against the label, used only for labelled data, and consistency with the teacher's prediction, used for every example. The teacher is never trained by gradient: its weights θ′ are the moving average of the student's θ.
<span class="nb-credit">Source: Tarvainen &amp; Valpola (2017), <a href="https://arxiv.org/abs/1703.01780">Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results</a>, Fig. 2.</span></figcaption>
</figure>

## FixMatch
FixMatch (Sohn et al. 2020) combines the two previous ideas into a method that is simple and, at the time, best on standard benchmarks. For each unlabelled image it makes two views:

- a **weak** augmentation $$\alpha(u)$$: random horizontal flip and a small translation; the prediction on it is reliable;
- a **strong** augmentation $$\mathcal{A}(u)$$: heavy distortions from RandAugment or CTAugment (colour, contrast, shear, posterise and more) followed by Cutout, which blanks a square region.

The model's prediction on the weak view becomes a hard pseudo-label, used only if it is confident, and the model is trained to predict that label on the strong view. With a labelled batch of $$B$$ images and an unlabelled batch of $$\mu B$$ images:

$$
\ell_s = \frac{1}{B} \sum_{b=1}^{B} \ell_{\text{CE}}\big(y_b,\; p_\theta(\cdot \mid \alpha(x_b))\big) ,
$$

$$
q_b = p_\theta(\cdot \mid \alpha(u_b)), \qquad \hat q_b = \arg\max_c\, q_{b,c} ,
$$

$$
\ell_u = \frac{1}{\mu B} \sum_{b=1}^{\mu B} \mathbb{1}\big[\max_c q_{b,c} \ge \tau\big]\; \ell_{\text{CE}}\big(\hat q_b,\; p_\theta(\cdot \mid \mathcal{A}(u_b))\big) ,
$$

$$
\mathcal{L} = \ell_s + \lambda_u\, \ell_u .
$$

The paper uses $$\tau = 0.95$$, $$\mu = 7$$ (seven unlabelled images per labelled one) and $$\lambda_u = 1$$. The pseudo-label $$\hat q_b$$ is treated as a constant: no gradient flows through the weak branch. Note the normalizer: $$\ell_u$$ is divided by the full unlabelled batch size, not by the number of examples that pass the threshold, so early in training, when few pass, the unsupervised term is small automatically; no ramp-up schedule is needed.

Why the asymmetry works: the weak view is close to the training distribution, so its prediction is the most trustworthy pseudo-label the model can produce. The strong view is hard, so matching the label there forces the model to become invariant to large distortions, which is the consistency regularization. Predicting the label of a hard view from the label of an easy view is also exactly what prevents the model from simply confirming itself on the same input.

Figure 4 shows the whole method for one unlabelled image.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-fixmatch.png" alt="Diagram: an unlabelled image of a horse branches into a weakly augmented copy (almost unchanged) and a strongly augmented copy (heavily distorted colours and a blanked region). The weak copy goes through the model to a prediction bar chart with a dashed threshold line, which one bar exceeds; this becomes a one-hot pseudo-label. The strong copy goes through the same model to a flatter prediction, and the cross-entropy H(p, q) between the pseudo-label and that prediction is the loss." width="600" loading="lazy">
<figcaption>Figure 4. FixMatch on one unlabelled image. The prediction on the weakly augmented view (top) clears the confidence threshold (dashed line), so its arg max becomes a one-hot pseudo-label. The same model's prediction on the strongly augmented view (bottom) is trained toward that label with cross-entropy. Had no class cleared the threshold, the image would contribute nothing to the loss.
<span class="nb-credit">Source: Sohn et al. (2020), <a href="https://arxiv.org/abs/2001.07685">FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence</a>, Fig. 1.</span></figcaption>
</figure>

### Which unlabelled images pass the threshold
A batch of six unlabelled photos, three classes (cat, dog, car), $$\tau = 0.95$$. The model's predictions on the weak views:

| image | p(cat) | p(dog) | p(car) | max | passes? | pseudo-label |
|---|---|---|---|---|---|---|
| u1 | 0.97 | 0.02 | 0.01 | 0.97 | yes | cat |
| u2 | 0.90 | 0.08 | 0.02 | 0.90 | no | none |
| u3 | 0.01 | 0.98 | 0.01 | 0.98 | yes | dog |
| u4 | 0.50 | 0.45 | 0.05 | 0.50 | no | none |
| u5 | 0.02 | 0.02 | 0.96 | 0.96 | yes | car |
| u6 | 0.40 | 0.30 | 0.30 | 0.40 | no | none |

Three images pass. Now the strong views of those three are predicted as u1: (0.70, 0.25, 0.05), u3: (0.20, 0.75, 0.05), u5: (0.10, 0.05, 0.85). The cross-entropy with the pseudo-label is minus the log of the probability on that class:

$$
-\log 0.70 = 0.357, \qquad -\log 0.75 = 0.288, \qquad -\log 0.85 = 0.163 .
$$

The three failing images contribute 0, and the sum is divided by all six:

$$
\ell_u = \frac{0.357 + 0.288 + 0.163 + 0 + 0 + 0}{6} = 0.134 .
$$

Notice u2: a 0.90 prediction is probably right, but it is skipped. That is the price of a high threshold: fewer wrong pseudo-labels, but the hard examples, the ones near the boundary where the model needs help, are used late or never. Later variants adapt the threshold for this reason: FlexMatch (Zhang et al. 2021) lowers it for the classes the model has learned least, and FreeMatch (Wang et al. 2023) starts it low and raises it as the model becomes more confident. Over training, as the model improves, more unlabelled images pass and the unsupervised term grows by itself.

### MixMatch
MixMatch (Berthelot et al. 2019), the method FixMatch simplified, builds soft pseudo-labels instead. It averages the predictions over $$K$$ augmentations of each unlabelled image and **sharpens** the average with a temperature $$T$$:

$$
\mathrm{Sharpen}(p, T)_c = \frac{p_c^{1/T}}{\sum_{c'} p_{c'}^{1/T}} .
$$

With $$T = 0.5$$, the average $$(0.6, 0.3, 0.1)$$ becomes $$(0.36, 0.09, 0.01) / 0.46 = (0.783, 0.196, 0.022)$$: lower entropy, as entropy minimization asks, but still soft. Labelled and unlabelled examples with their (pseudo-)labels are then combined with MixUp, which trains on convex combinations of pairs of inputs and of their labels. FixMatch showed that most of this machinery can be replaced by a threshold and a strong augmentation.

## Label propagation on a graph
Label propagation passes labels from each point to its neighbours. Take four points in a row, $$1 - 2 - 3 - 4$$. Point 1 is labelled class 1, so its score is $$f_1 = 1$$. Point 4 is labelled class 0, so $$f_4 = 0$$. Points 2 and 3 have no label and start at 0. In each round, every unlabelled point takes the average of its two neighbours' scores from the round before:

| round | $$f_1$$ | $$f_2$$ | $$f_3$$ | $$f_4$$ |
|---|---|---|---|---|
| start | 1 | 0 | 0 | 0 |
| 1 | 1 | 0.5 | 0 | 0 |
| 2 | 1 | 0.5 | 0.25 | 0 |
| 3 | 1 | 0.625 | 0.25 | 0 |
| 4 | 1 | 0.625 | 0.3125 | 0 |
| after many rounds | 1 | 0.667 | 0.333 | 0 |

Point 2, next to the class 1 label, ends above 0.5 and is predicted class 1. Point 3 ends below 0.5 and is predicted class 0.

**With real data** the points form a graph. Its nodes are all $$n = n_l + n_u$$ points, labelled and unlabelled, and each edge has a weight $$W_{ij}$$ that is large when the two points are close. A common choice is $$W_{ij} = \exp(-\lVert x_i - x_j \rVert^2 / 2\sigma^2)$$ for each point's $$k$$ nearest neighbours and 0 otherwise. In practice the points are embeddings from a pretrained encoder, not raw pixels.

**What the averaging achieves.** Let $$f_i$$ be the score for class 1 at node $$i$$, fixed to $$f_i = y_i \in \{0, 1\}$$ on labelled nodes. The smoothness assumption says that connected nodes should have similar scores. So we want a small value of

$$
E(f) = \frac{1}{2} \sum_{i, j} W_{ij} (f_i - f_j)^2 ,
$$

which grows when two strongly connected nodes have different scores.

### The iterative update
The scores that minimize $$E$$ are exactly those where every unlabelled node equals the average of its neighbours. To see this, set the derivative with respect to an unlabelled $$f_i$$ to zero. The term $$(f_i - f_j)^2$$ appears twice in the double sum, once as $$(i, j)$$ and once as $$(j, i)$$, and $$W$$ is symmetric, so

$$
\frac{\partial E}{\partial f_i} = 2 \sum_j W_{ij} (f_i - f_j)
$$

$$
= 2 \Big( d_i f_i - \sum_j W_{ij} f_j \Big) = 0, \qquad d_i = \sum_j W_{ij} ,
$$

$$
f_i = \frac{1}{d_i} \sum_j W_{ij} f_j .
$$

This is the weighted average of the neighbours' scores, where close neighbours count more. A function with this property is called a **harmonic function** on the graph (Zhu, Ghahramani and Lafferty 2003).

To update all nodes at once, divide each row of $$W$$ by its sum: $$P = D^{-1} W$$, with $$D$$ the diagonal matrix of the sums $$d_i$$. Then repeat what we did by hand:

$$
f \leftarrow P f, \quad \text{then reset } f_i = y_i \text{ on the labelled nodes} .
$$

Labels flow outward along the edges, a step at a time, which is where the name comes from.

For $$C$$ classes, run the same update on a matrix $$F \in \mathbb{R}^{n \times C}$$ with one column per class and predict $$\arg\max_c F_{ic}$$; that is how Figure 1 was computed.

There is also a reading in terms of chance. $$P_{ij}$$ is the probability that a walker at node $$i$$ who picks an edge at random steps to $$j$$. Then $$f_i$$ is the probability that a walk starting at $$i$$ reaches a labelled node of class 1 before one of class 0.

### The closed form
Order the nodes labelled first and split $$P$$ into blocks:

$$
P = \begin{pmatrix} P_{ll} & P_{lu} \\ P_{ul} & P_{uu} \end{pmatrix}, \qquad f = \begin{pmatrix} f_l \\ f_u \end{pmatrix} .
$$

The fixed point of the iteration satisfies $$f_u = P_{ul} f_l + P_{uu} f_u$$. Solve for $$f_u$$:

$$
(I - P_{uu})\, f_u = P_{ul}\, f_l
$$

$$
f_u = (I - P_{uu})^{-1} P_{ul}\, f_l .
$$

For the four points above, the two conditions are $$f_2 = (1 + f_3)/2$$ and $$f_3 = (f_2 + 0)/2$$. Solving them gives $$f_2 = 2/3$$ and $$f_3 = 1/3$$, the values the rounds were approaching: the labels interpolate linearly along the chain.

**When it works.** $$I - P_{uu}$$ is invertible when every unlabelled node is connected to some labelled node. A random walk among the unlabelled nodes then always leaves them in the end, so $$P_{uu}^t \to 0$$. The iteration converges to this solution for the same reason.

**Cost.** The closed form needs a solve with an $$n_u \times n_u$$ matrix, so for large graphs the sparse iteration is used.

**Label spreading** (Zhou et al. 2004) is a popular variant that lets labelled nodes change too, so it tolerates a few wrong labels. It repeats $$F \leftarrow \alpha S F + (1 - \alpha) Y$$: each node mixes its neighbours' scores with its own given label $$Y$$. Here $$S = D^{-1/2} W D^{-1/2}$$ is a symmetrically normalized $$W$$ and $$0 < \alpha < 1$$. It converges to $$F^* = (1 - \alpha)(I - \alpha S)^{-1} Y$$.

Graph methods are only as good as the graph. On raw pixels, nearest neighbours reflect colour and background more than class; on features from a good pretrained encoder, they work well, and propagation on such features is a cheap and strong baseline.

## Pretraining first
Since about 2020 the strongest way to use a large unlabelled set is often not a classic semi-supervised loss but **self-supervised pretraining followed by fine-tuning** on the few labels ([[Self-Supervised Learning]], [[Transfer Learning]]). The unlabelled data shape the representation; the labels then only have to draw a boundary in a space where the classes are already clustered, which is the cluster assumption made true by construction. SimCLRv2 (Chen et al. 2020) showed the three-stage version: pretrain a large network self-supervised, fine-tune it on 1% or 10% of ImageNet's labels, then distil it into a student on the unlabelled data using the fine-tuned model's soft predictions ([[Knowledge Distillation]]), which is a form of self-training. Bigger pretrained models were more label-efficient. In language the same holds: a pretrained language model fine-tuned on a few hundred examples, or prompted with a few in context, usually beats any semi-supervised method trained from scratch. The two can be combined, with FixMatch-style consistency on top of a pretrained backbone when there are many unlabelled examples from the target task, but measure the gain: Zhang et al. (2025) found that parameter-efficient fine-tuning of a vision foundation model on the labels alone often matches semi-supervised methods.

### Noisy Student
Noisy Student (Xie et al. 2020) showed that plain self-training works at very large scale if the student is **noised**. Train a teacher on labelled ImageNet; use it to pseudo-label a much larger set of unlabelled web images (about 300 million); train a student that is equal or larger than the teacher on labelled plus pseudo-labelled data, with strong noise: RandAugment on the inputs, dropout and stochastic depth in the model; then make the student the new teacher and repeat. The teacher predicts on clean images, the student learns on noised ones, the FixMatch asymmetry again. The result improved ImageNet accuracy and especially robustness benchmarks over the same architecture trained on labels alone. Speech recognition uses the same loop, with a strong model transcribing unlabelled audio for the next one.

## Evaluating semi-supervised methods fairly
Semi-supervised papers are easy to over-read. Oliver et al. (2018), "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms", gave the supervised baseline the same tuning budget as the methods, and the gains shrank. For the Π-model on CIFAR-10 with 4,000 labels, the original paper reported an error falling from 34.85% to 12.36%; Oliver et al. measured 20.26% to 16.37%. Unlabelled data from classes outside the labelled set could even make a method worse than using the labels alone. The checklist:

- **Same labelled split, same backbone, same training budget** for every method and for the supervised baseline. The baseline must be tuned as carefully as the method; with good augmentation and regularization it is often much stronger than reported.
- **A realistic validation set.** If only 250 labels exist, there is no 5,000-image labelled validation set to tune hyperparameters on. Tuning on a large validation set quietly uses far more labels than the method claims. Use a validation set no larger than the labelled set allows, or cross-validation on it ([[Train, Validation and Test Sets]]), and report how hyperparameters were chosen.
- **Several labelled splits.** With 25 labels per class, which 25 matters a lot. Report the mean and spread over several random draws of the labelled set, not one seed ([[Experiments and Statistics]]).
- **Compare against transfer.** Fine-tuning a pretrained model on the same labels is the baseline to beat in practice.
- **Test with realistic unlabelled data.** Unlabelled sets with extra classes or a different class balance than the labelled set are the normal case outside benchmarks; check that the method does not get worse than ignoring them.
- **Report the label count, not just the percentage**, and the accuracy with all labels as the ceiling.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">FixMatch with $$\tau = 0.95$$ sees four unlabelled images whose top weak-view probabilities are 0.98, 0.93, 0.96 and 0.50. On the strong views, the two images that pass give probabilities 0.8 and 0.5 to their pseudo-labels. Compute $$\ell_u$$.</summary>

Only the images at 0.98 and 0.96 pass the threshold. Their losses are $$-\ln 0.8 = 0.223$$ and $$-\ln 0.5 = 0.693$$, and the sum is divided by all four images, not by the two that pass:

$$
\ell_u = \frac{0.223 + 0.693 + 0 + 0}{4} = 0.229 .
$$

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does FixMatch take the pseudo-label from the weak view and train on the strong view, rather than the other way round?</summary>

The weak view is close to the training distribution, so its prediction is the most trustworthy label the model can produce. Matching that label on a heavily distorted view forces invariance to large changes, which is the consistency part. Predicting on the same easy view would let the model just confirm its own guess (see [FixMatch](#fixmatch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Adding unlabelled data cannot hurt: at worst the model ignores it." What is wrong with this?</summary>

Every method builds in a link between $$p(x)$$ and $$p(y \mid x)$$, such as the cluster assumption, and uses it. If a class boundary runs through a dense region, or the unlabelled set contains classes missing from the labelled set or a different class balance, that link pushes the boundary to the wrong place and accuracy can drop below the labelled-only model (see [When it cannot help](#when-it-cannot-help)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On a path of five nodes $$1 - 2 - 3 - 4 - 5$$ with unit edge weights, node 1 is labelled $$f_1 = 1$$ and node 5 is labelled $$f_5 = 0$$. What scores does label propagation give nodes 2, 3 and 4?</summary>

Each unlabelled score is the average of its neighbours, so the labels interpolate linearly along the chain: $$f_2 = 0.75$$, $$f_3 = 0.5$$, $$f_4 = 0.25$$. Check: $$(1 + 0.5)/2 = 0.75$$, $$(0.75 + 0.25)/2 = 0.5$$ and $$(0.5 + 0)/2 = 0.25$$ (see [The iterative update](#the-iterative-update)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have 100 labelled and a million unlabelled product photos, plus a good pretrained image encoder. What should you try first, and what baseline must any semi-supervised method beat?</summary>

Start from the pretrained encoder: a linear probe or fine-tuning on the 100 labels, or label propagation on its features. That transfer baseline, tuned as carefully as the method, is what a semi-supervised loss must beat; FixMatch-style consistency on top of the pretrained backbone can still add accuracy when the unlabelled photos come from the same task (see [Pretraining first](#pretraining-first)).

</details>

## Learn more
- [Sohn et al., FixMatch](https://arxiv.org/abs/2001.07685): Figure 1 and Algorithm 1 are the whole method; the ablations on threshold and augmentation are worth reading.
- [Berthelot et al., MixMatch](https://arxiv.org/abs/1905.02249) and [Tarvainen and Valpola, Mean Teacher](https://arxiv.org/abs/1703.01780): sharpening plus MixUp, and the EMA teacher.
- [Xie et al., Self-training with Noisy Student](https://arxiv.org/abs/1911.04252): self-training at scale and why the student must be noised.
- Oliver et al., "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms" (NeurIPS 2018): the evaluation pitfalls above, with experiments.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-12-05-semi-supervised/): the post "Learning with not Enough Data Part 1: Semi-Supervised Learning" surveys consistency, pseudo-labelling and hybrid methods.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Book 1, the chapter on learning with fewer labelled examples (semi-supervised learning, label propagation).
- Zhu, "Semi-Supervised Learning Literature Survey" (2005) and Chapelle, Schölkopf and Zien (eds.), *Semi-Supervised Learning* (2006): the classical assumptions, graph methods and transductive SVMs.
