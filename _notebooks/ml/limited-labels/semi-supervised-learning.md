---
title: Semi-Supervised Learning
updated: 2027-01-02
order: 3
tags: [limited-labels, semi-supervised]
aliases: [Semi-Supervised, Pseudo-Labeling, Self-Training, Consistency Regularization, FixMatch]
---
> **Why it matters.** Often a few hundred examples are labelled and a million are not: transcribed speech versus hours of raw audio, a few tagged product photos versus the whole catalogue, a handful of rated reviews versus the whole site. Semi-supervised learning trains on both. The few labels say what the classes are, and the unlabelled examples show where the boundary between the classes can lie. On some standard test datasets this gives almost the same accuracy as having all the labels, with only a few percent of them. On other data it does not help, or even hurts. This note explains the methods, when they can help, and how to test them fairly.

**Builds on:** [[Transfer Learning]] · [[Self-Supervised Learning]] · [[Entropy]] · [[k-Means Clustering]] · [[k-Nearest Neighbors]] · [[Regularization]] · [[Train, Validation and Test Sets]]<br>**Leads to:** [[Weak Supervision]] · [[Multiple Instance Learning]] · [[Experiments and Statistics]] · [[Graph Neural Networks]]
{: .nb-path}

## A few labels, many unlabelled examples
There are two sets of data. The labelled set $$D_l = \{(x_i, y_i)\}_{i=1}^{n_l}$$ has $$n_l$$ inputs $$x_i$$ with labels $$y_i$$. The unlabelled set $$D_u = \{u_j\}_{j=1}^{n_u}$$ has $$n_u$$ inputs $$u_j$$ without labels. Both come from the same source, and $$n_u$$ is much larger than $$n_l$$.

A standard test uses CIFAR-10, a dataset of small photos in 10 classes with 50,000 training images. Only 250 of them, 25 per class, keep their labels. The other 49,750 are treated as unlabelled. So a method may use 0.5% of the labels. FixMatch, described below, reached about 95% accuracy on new images this way, close to what the same network reaches with all 50,000 labels.

How can examples without labels say anything about labels? Look at Figure 1. It shows 140 points: two with a label, one per class, and 138 without. In this artificial example each crescent is one class. If we see only the two labelled points, the natural choice is to give every other point the label of the nearer one ([[k-Nearest Neighbors]] with $$k = 1$$). The boundary is then the straight dashed line halfway between the two. It cuts through both crescents and gets 22 of the 138 unlabelled points wrong. But the unlabelled points show the shape of the data: two crescents with a gap between them. The green boundary follows the gap and gets every point right. It was found by label propagation, explained later in this note.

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
<figcaption>Figure 1. Two crescents ("two moons"), 140 artificial points made with the scikit-learn function make_moons (noise 0.08), two of them labelled. The dashed line uses the labels alone and misclassifies 22 points. The green curve is the boundary after label propagation, where each point is linked to its 8 nearest neighbours: it follows the gap, where there are few points, and gets every point right.</figcaption>
</figure>

## When unlabelled data can help
Figure 1 works because of an assumption: each crescent belongs to one class. In general, the assumption is that the classes follow the way the inputs are spread out. Write $$p(x)$$ for the density of the inputs: it is high where there are many examples and low where there are few. There are three common versions of the assumption.

- **Smoothness.** If two points are close and many points lie around them, they probably have the same label. "Close" means that you can go from one to the other in small steps from point to point. In Figure 1 the tip of the lower crescent is not far from the upper one in a straight line, but there are no points in between to step on.
- **Cluster assumption, or low-density separation.** Points in the same cluster usually have the same label. Said the other way round, the boundary between classes should run where $$p(x)$$ is low. In Figure 1 that is the gap between the crescents.
- **Manifold assumption.** A photo of 224×224 pixels with 3 colours is a list of about 150,000 numbers, but almost all such lists look like noise. Real photos change in far fewer ways: the object turns, the light changes, the camera moves. So the real data lie near a much lower-dimensional surface inside the space of all lists, called a **manifold**, and the label changes little over short distances on it. Unlabelled photos show where this surface lies, so that distances can be measured along it and not pixel by pixel.

If the cluster assumption held perfectly, the work would be simple: find the clusters without labels ([[k-Means Clustering]]), then one label per cluster names the whole cluster.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kmeans" data-config='{"k":4}'></div>
<figcaption>Try it: k-means finds the four groups without any labels. If the cluster assumption holds, labelling one point per cluster is enough to label everything; if a class boundary ran through the middle of a blob, no amount of unlabelled data would reveal it.</figcaption>
</figure>

### When it cannot help
Unlabelled data only tell us which inputs are common, $$p(x)$$. What a classifier needs is $$p(y \mid x)$$, the probability of each label $$y$$ for a given input $$x$$. Unlabelled data help only if the first says something about the second.

**Two cases on a line.** Inputs are numbers from 0 to 10, and the class changes somewhere in between.

- The unlabelled points form two groups, one around 2 and one around 8, with nothing near 5. The class probably changes in the gap, so the unlabelled points tell us where to put the boundary.
- The unlabelled points are spread evenly from 0 to 10, and the class changes at 7. A million such points look the same whether the change is at 3, 5 or 7. They say nothing about the boundary; only labels can.

So semi-supervised learning needs a **link** between $$p(x)$$ and $$p(y \mid x)$$. Every method below assumes such a link, for example that the boundary avoids crowded regions, that neighbouring points share a label, or that a slightly changed input keeps its label.

**A wrong link hurts.** If a class boundary runs through a dense region, a method that pushes the boundary into low-density regions moves it to the wrong place, and the result can be worse than with the labels alone. The unlabelled data can also be of a different kind than the labelled data. They may contain extra classes, such as photos of birds when the labels are only "cat" and "dog", or the classes may come in different proportions. Experiments that include such data often show smaller gains than the original papers, and sometimes losses (see the last section).

**A rule of thumb from causality** (Schölkopf et al. 2012). Ask which causes which:

- The label causes the input: the object in the photo causes its pixels. Then the inputs of each class form their own group, $$p(x)$$ is the sum of these groups, and its shape can show where the classes are.
- The input causes the label: the weather of the past week decides whether a field is dry. Which weather is common, $$p(x)$$, says nothing about how weather dries a field, $$p(y \mid x)$$. Then unlabelled data help little.

**The same point as a calculation.** This part uses [[Bayes' Theorem]]. Suppose the classifier $$p(y \mid x, \theta)$$ has parameters $$\theta$$, and the density of the inputs, $$p(x \mid \mu)$$, has its own parameters $$\mu$$. Suppose also that before we see any data, the two are independent, so knowing one says nothing about the other: $$p(\theta, \mu) = p(\theta)\, p(\mu)$$. Bayes' theorem multiplies these starting beliefs by the probability of the data: a factor for each label and each input in $$D_l$$, and a factor for each input in $$D_u$$. ($$\propto$$ means "equal up to a constant factor", and $$\prod$$ is a product.) Then sort the factors by parameter:

$$
p(\theta, \mu \mid D_l, D_u) \propto p(\theta)\, p(\mu) \prod_{i=1}^{n_l} p(y_i \mid x_i, \theta)\, p(x_i \mid \mu) \prod_{j=1}^{n_u} p(u_j \mid \mu)
$$

$$
= \Big[ p(\theta) \prod_{i} p(y_i \mid x_i, \theta) \Big] \cdot \Big[ p(\mu) \prod_{i} p(x_i \mid \mu) \prod_{j} p(u_j \mid \mu) \Big] .
$$

The first bracket holds everything we learn about $$\theta$$, and it contains only the labelled data. The unlabelled set $$D_u$$ appears only in the second bracket, which is about $$\mu$$. Without a link between $$\theta$$ and $$\mu$$, unlabelled data change nothing about the classifier.

## Entropy minimization
The cluster assumption says the boundary should avoid crowded regions. A classifier is uncertain near its boundary: a point right on it gets probabilities (0.5, 0.5). So if the classifier is **confident** on all unlabelled points, none of them lies near the boundary. Grandvalet and Bengio (2004) turned this into a loss. They measure uncertainty by the [[Entropy]] $$H$$ of the predicted probabilities. For two classes it is $$\log 2 \approx 0.69$$ for (0.5, 0.5), 0.33 for (0.9, 0.1) and 0.06 for (0.99, 0.01).

Write $$p_\theta(\cdot \mid u)$$ for the list of probabilities that the model with weights $$\theta$$ gives to the $$C$$ classes for input $$u$$, and $$\ell_{\text{CE}}$$ for the usual cross-entropy loss. The total loss is the cross-entropy on the labelled data plus $$\lambda$$ times the average entropy on the unlabelled data:

$$
\mathcal{L} = \frac{1}{n_l} \sum_{i=1}^{n_l} \ell_{\text{CE}}\big(y_i, p_\theta(\cdot \mid x_i)\big) + \lambda\, \frac{1}{n_u} \sum_{j=1}^{n_u} H\big(p_\theta(\cdot \mid u_j)\big), \qquad H(p) = -\sum_{c=1}^{C} p_c \log p_c .
$$

The entropy is 0 when one class gets probability 1, and $$\log C$$ when all classes get the same probability. Making it small moves the boundary away from the unlabelled points, to a place where there are few. Transductive SVMs use the same idea: they look for the boundary with the widest margin to the unlabelled points as well as the labelled ones ([[Support Vector Machines]]).

There is a risk. A wrong prediction made with full confidence also has entropy 0. A large network can become confident about every unlabelled example early in training, when many of its guesses are still wrong, and then has no reason to change them. So entropy minimization is rarely used alone today. But it is a part of pseudo-labelling and of MixMatch, both described below.

## Pseudo-labelling and self-training
**Self-training** is one of the oldest and simplest methods. Train a model on the labelled data. Let it predict the unlabelled data. Treat its confident predictions as if they were labels, train again, and repeat.

With neural networks this is usually done during training, batch by batch, and is called **pseudo-labelling** (Lee 2013). For each unlabelled example $$u_j$$, take the class that the current model finds most likely, $$\hat y_j = \arg\max_c p_\theta(c \mid u_j)$$. This is the pseudo-label. Use it as the target if its probability is at least a threshold $$\tau$$, for example 0.95. The symbol $$\mathbb{1}[\dots]$$ is 1 when the condition in the brackets holds and 0 otherwise, so the other examples add nothing:

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j=1}^{n_u} \mathbb{1}\big[\max_c p_\theta(c \mid u_j) \ge \tau\big]\; \ell_{\text{CE}}\big(\hat y_j, p_\theta(\cdot \mid u_j)\big) .
$$

Lee's original version had no threshold: it used every unlabelled example and raised the weight of $$\mathcal{L}_u$$ slowly from zero. The confidence threshold was added in later work and is now standard. Pseudo-labelling is closely related to entropy minimization. If the model predicts (0.96, 0.04) and is trained towards (1, 0), its prediction moves to something like (0.97, 0.03), which has a lower entropy. With a threshold this happens only on points where the model is already confident. Figure 2 compares the two losses.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-unlabelled-losses.png" alt="Three bell-shaped curves of loss on an unlabelled example, from 0 to 0.7, against the logit of a binary classifier from -8 to 8. All three peak at 0.69 at logit 0. Entropy minimization (blue) is the widest and smooth at the top; self-training (red) has a sharp cusp at 0 and falls fastest; the sharpened target with T = 1/2 (green) lies between them, smooth at the top." width="480" loading="lazy">
<figcaption>Figure 2. The loss that three methods put on one unlabelled example of a binary classifier, against its logit, the score before the sigmoid (0 is the decision boundary, where both classes have probability 0.5). All three are largest, log 2 ≈ 0.69, on the boundary and vanish as the prediction becomes confident in either direction, so each pushes unlabelled points away from the boundary. Entropy minimization (blue) stays above 0 furthest from the boundary. Self-training on the model's own predicted class, here without a threshold (red), has a sharp peak at 0 and falls fastest. MixMatch (green), explained below, lies in between.
<span class="nb-credit">Source: Kevin P. Murphy (2022), <a href="https://probml.github.io/pml-book/book1.html">Probabilistic Machine Learning: An Introduction</a>, Fig. 19.9. Figure file MIT licence (probml/pml-book).</span></figcaption>
</figure>

The main way this fails is **confirmation bias**. Suppose the model calls a photo of a fox "dog" with probability 0.96. It is then trained on the label "dog", becomes more confident, and gives the same wrong label in the next round. Similar photos of foxes are pulled along. All defences limit how much the model can learn from its own mistakes:

- a high **confidence threshold** $$\tau$$, so only predictions likely to be right are used (at the cost of ignoring hard examples);
- **class-balanced selection**: take the most confident examples of each class, and not the most confident overall, so that classes that are easy to recognize do not supply nearly all pseudo-labels;
- pseudo-labels from a **separate model**, called the teacher, and not from the model being trained, the student. The teacher can be an earlier model or an average of past versions of the student;
- **noise and augmentation** (random changes to the image) on the student's input, so that it has to do more than repeat the teacher's answer. This is central to FixMatch and Noisy Student below.

The threshold is useful only if the probabilities can be trusted. Many networks give 0.95 or more even when they are wrong far more often than 5% of the time. Checking and correcting this is called [[Calibration and Uncertainty|calibration]].

## Consistency regularization
Here is a different way to use unlabelled data. A photo shifted by a few pixels still shows the same object, so the prediction should not change either. Take an unlabelled example, change it at random in two different ways, and ask for the same prediction both times. Nobody needs to know the correct label for this. Typical changes are added noise, augmentation, and **dropout**, which switches off random units inside the network ([[Regularization]]). The result is the smoothness assumption put into practice: inputs that differ only in such ways get the same label.

### The Π-model
The Π-model (Laine and Aila 2017; Sajjadi et al. 2016 proposed the same idea) does exactly this. Each unlabelled example $$u_j$$ goes through the network twice with different random augmentation and dropout. Call the two versions $$\tilde u_j$$ and $$\tilde u'_j$$. The loss is the squared distance between the two lists of predicted probabilities:

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j} \big\lVert p_\theta(\cdot \mid \tilde u_j) - p_\theta(\cdot \mid \tilde u'_j) \big\rVert^2 .
$$

This term is added to the loss on the labelled data. Its weight starts at 0 and rises during the first part of training, because early predictions are close to random and there is no point in making them agree. A weakness remains: the network is its own target. It changes at every step, so the target jumps around too.

### Mean Teacher
Mean Teacher (Tarvainen and Valpola 2017) makes the target more stable by computing it with a second network, the **teacher**. After every training step $$t$$, each teacher weight $$\theta'$$ moves a small part of the way towards the current student weight $$\theta$$ (an **exponential moving average**). The student is then trained to agree with the teacher:

$$
\theta'_t = \alpha\, \theta'_{t-1} + (1 - \alpha)\, \theta_t ,
$$

$$
\mathcal{L}_u = \frac{1}{n_u} \sum_{j} \big\lVert p_\theta(\cdot \mid \tilde u_j) - p_{\theta'}(\cdot \mid \tilde u'_j) \big\rVert^2 ,
$$

with $$\alpha$$ between 0.99 and 0.999. So the teacher is a weighted average of the past students, reaching back roughly $$1/(1-\alpha)$$ steps: 100 steps for $$\alpha = 0.99$$ and 1,000 for $$\alpha = 0.999$$. [[Self-Supervised Learning]] derives this for BYOL and DINO, which use the same update. Such an average usually predicts more accurately than the latest weights, and it changes slowly. So the student gets targets that are both better and steadier.

Virtual adversarial training (VAT) uses the same idea of agreement. Its change to the input is not random: among all changes of a given small size, it takes approximately the one that alters the prediction most.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-mean-teacher.png" alt="Diagram. A labelled input image of a house number 3 goes into two networks drawn as stacks of layers: an orange student model with parameters theta and noise eta, and a blue teacher model with parameters theta prime and noise eta prime. An arrow labelled exponential moving average goes from theta to theta prime. Each network outputs a bar chart of class probabilities, both peaking at 3. A classification cost links the student's output to the one-hot label 3 on the left; a consistency cost links the student's and the teacher's outputs." width="640" loading="lazy">
<figcaption>Figure 3. Mean Teacher on one labelled example. The same input passes through the student (orange) and the teacher (blue), each with its own noise η, η′. The student is trained on two costs: classification against the label, used only for labelled data, and consistency with the teacher's prediction, used for every example. The teacher is never trained by gradient: its weights θ′ are the moving average of the student's θ.
<span class="nb-credit">Source: Tarvainen &amp; Valpola (2017), <a href="https://arxiv.org/abs/1703.01780">Mean teachers are better role models: Weight-averaged consistency targets improve semi-supervised deep learning results</a>, Fig. 2.</span></figcaption>
</figure>

## FixMatch
FixMatch (Sohn et al. 2020) combines pseudo-labels with consistency. When it was published it had the best results on most of the standard tests. For each unlabelled image $$u$$ it makes two changed versions (**views**):

- a **weak** augmentation $$\alpha(u)$$: the image is flipped left to right half of the time and shifted by a few pixels. It looks almost like the original, so the prediction on it is the more reliable one. (Here $$\alpha$$ names the augmentation, not the averaging factor of Mean Teacher.)
- a **strong** augmentation $$\mathcal{A}(u)$$: the colours, the contrast and the shape are distorted heavily, by changes that the methods RandAugment or CTAugment pick at random. Then Cutout paints over a square region.

The model predicts the weak view. If it is confident, the predicted class becomes the pseudo-label, and the model is trained to give this label to the strong view.

In formulas, each training step uses $$B$$ labelled images $$x_b$$ with labels $$y_b$$, and $$\mu$$ times as many unlabelled images $$u_b$$. The first line is the ordinary loss on the labelled images. The second computes the probabilities $$q_b$$ on the weak view and the pseudo-label $$\hat q_b$$. The third is the loss on the strong views, where the bracket $$\mathbb{1}[\dots]$$ keeps only images with a confident prediction. The last adds the two, with a weight $$\lambda_u$$:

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

The paper uses the threshold $$\tau = 0.95$$, $$\mu = 7$$ (seven unlabelled images per labelled one) and $$\lambda_u = 1$$. The pseudo-label is treated as a fixed target: no gradient is computed through the prediction on the weak view. Also, $$\ell_u$$ is divided by the number of all unlabelled images in the batch, not by the number that pass the threshold. Early in training few images pass, so $$\ell_u$$ is small by itself, and its weight need not be raised step by step as in the Π-model.

**Why use two different views?** The weak view is almost a normal image, so the model is most often right on it. The strong view is hard. To give it the same label, the model must learn to recognize the object in spite of large distortions, and that is something new to learn. If both views were the same easy image, the model would be asked to repeat an answer it already gives with 95% confidence, and would learn almost nothing.

Figure 4 shows the whole method for one unlabelled image.

<figure class="nb-fig">
<img src="/assets/img/notebook/semi-supervised-learning-fixmatch.png" alt="Diagram: an unlabelled image of a horse branches into a weakly augmented copy (almost unchanged) and a strongly augmented copy (heavily distorted colours and a blanked region). The weak copy goes through the model to a prediction bar chart with a dashed threshold line, which one bar exceeds; this becomes a one-hot pseudo-label. The strong copy goes through the same model to a flatter prediction, and the cross-entropy H(p, q) between the pseudo-label and that prediction is the loss." width="600" loading="lazy">
<figcaption>Figure 4. FixMatch on one unlabelled image. The prediction on the weakly augmented view (top) clears the confidence threshold (dashed line), so the most likely class becomes the pseudo-label (probability 1 for that class, 0 for the others). The same model's prediction on the strongly augmented view (bottom) is trained toward that label with cross-entropy. Had no class cleared the threshold, the image would contribute nothing to the loss.
<span class="nb-credit">Source: Sohn et al. (2020), <a href="https://arxiv.org/abs/2001.07685">FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence</a>, Fig. 1.</span></figcaption>
</figure>

### Which unlabelled images pass the threshold
Take a batch of six unlabelled photos, u1 to u6, three classes (cat, dog, car) and the threshold $$\tau = 0.95$$. Suppose the model predicts these probabilities on the weak views:

| image | p(cat) | p(dog) | p(car) | max | passes? | pseudo-label |
|---|---|---|---|---|---|---|
| u1 | 0.97 | 0.02 | 0.01 | 0.97 | yes | cat |
| u2 | 0.90 | 0.08 | 0.02 | 0.90 | no | none |
| u3 | 0.01 | 0.98 | 0.01 | 0.98 | yes | dog |
| u4 | 0.50 | 0.45 | 0.05 | 0.50 | no | none |
| u5 | 0.02 | 0.02 | 0.96 | 0.96 | yes | car |
| u6 | 0.40 | 0.30 | 0.30 | 0.40 | no | none |

Three images pass. Now the model predicts the strong views of those three. Suppose it gives the probabilities (cat, dog, car) as u1: (0.70, 0.25, 0.05), u3: (0.20, 0.75, 0.05), u5: (0.10, 0.05, 0.85). The cross-entropy is minus the log of the probability of the pseudo-label, which is cat for u1 (0.70), dog for u3 (0.75) and car for u5 (0.85):

$$
-\log 0.70 = 0.357, \qquad -\log 0.75 = 0.288, \qquad -\log 0.85 = 0.163 .
$$

The three failing images contribute 0, and the sum is divided by all six:

$$
\ell_u = \frac{0.357 + 0.288 + 0.163 + 0 + 0 + 0}{6} = 0.134 .
$$

Look at u2. The model gives "cat" a probability of 0.90, which is probably right, but the image is not used. A high threshold lets through fewer wrong pseudo-labels, but it also leaves out the less certain images, from which the model could learn most. As the model improves, more images pass. Later methods change the threshold during training. FlexMatch (Zhang et al. 2021) uses a lower one for classes that the model has learned less well so far. FreeMatch (Wang et al. 2023) starts low and raises it as the model becomes more confident.

### MixMatch
MixMatch (Berthelot et al. 2019) came before FixMatch. Its pseudo-label is not one class but a list of probabilities (a **soft** label). It predicts $$K$$ different augmentations of each unlabelled image, averages the predictions, and then **sharpens** the average $$p$$: the largest probability is made larger and the others smaller. Each probability $$p_c$$ is raised to the power $$1/T$$, where $$T$$ is called the temperature, and the results are divided by their sum so that they add up to 1 again:

$$
\mathrm{Sharpen}(p, T)_c = \frac{p_c^{1/T}}{\sum_{c'} p_{c'}^{1/T}} .
$$

Take $$T = 0.5$$, so $$1/T = 2$$ and every probability is squared. The average $$(0.6, 0.3, 0.1)$$ becomes $$(0.36, 0.09, 0.01)$$, with sum 0.46, and after dividing $$(0.783, 0.196, 0.022)$$. The entropy is lower, as in entropy minimization, but the other classes keep some probability.

The labelled and unlabelled examples, with their labels and pseudo-labels, are then combined with **MixUp**. It takes two examples and trains on a weighted average of both, for instance 0.8 times a cat image plus 0.2 times a dog image, with the target 0.8 cat and 0.2 dog. FixMatch later reached higher accuracy without sharpening and MixUp, with just the threshold and the strong augmentation.

## Label propagation on a graph
Label propagation passes labels from each point to its neighbours. Take four points in a row, $$1 - 2 - 3 - 4$$, where a line means "neighbours". Give each point $$i$$ a score $$f_i$$ between 0 and 1 that says how much it looks like class 1. Point 1 is labelled class 1, so its score is $$f_1 = 1$$. Point 4 is labelled class 0, so $$f_4 = 0$$. These two never change. Points 2 and 3 have no label and start at 0. In each round, every unlabelled point takes the average of its two neighbours' scores from the round before:

| round | $$f_1$$ | $$f_2$$ | $$f_3$$ | $$f_4$$ |
|---|---|---|---|---|
| start | 1 | 0 | 0 | 0 |
| 1 | 1 | 0.5 | 0 | 0 |
| 2 | 1 | 0.5 | 0.25 | 0 |
| 3 | 1 | 0.625 | 0.25 | 0 |
| 4 | 1 | 0.625 | 0.3125 | 0 |
| after many rounds | 1 | 0.667 | 0.333 | 0 |

For example, in round 3 point 2 gets $$(f_1 + f_3)/2 = (1 + 0.25)/2 = 0.625$$, with the value 0.25 from round 2. Point 2, next to the class 1 label, ends above 0.5 and is predicted class 1. Point 3 ends below 0.5 and is predicted class 0.

**With real data** the points form a **graph**: each of the $$n = n_l + n_u$$ examples, labelled or not, is a node, and nearby examples are joined by an edge. In practice "nearby" is measured between embeddings from a pretrained encoder, not between raw pixels. Each edge between $$i$$ and $$j$$ has a weight $$W_{ij}$$ that is larger the closer the two are. A common choice is $$W_{ij} = \exp(-\lVert x_i - x_j \rVert^2 / 2\sigma^2)$$. It is 1 for distance 0 and about 0.61 for distance $$\sigma$$, so the number $$\sigma$$ sets what counts as close. Only the $$k$$ nearest neighbours of each point get an edge; all other weights are 0.

**What the averaging achieves.** As before, $$f_i$$ is the score of node $$i$$ for class 1, and on labelled nodes it is fixed to the label $$y_i$$, 0 or 1. The smoothness assumption says that connected nodes should have similar scores. To measure how well a set of scores does this, take the squared difference for every pair of nodes, multiply by the weight of their edge, and add up (the sum counts each pair twice, hence the ½):

$$
E(f) = \frac{1}{2} \sum_{i, j} W_{ij} (f_i - f_j)^2 .
$$

In the row of four points, with all edge weights 1, the start $$(1, 0, 0, 0)$$ has $$E = 1^2 + 0 + 0 = 1$$, and the final scores $$(1, 0.667, 0.333, 0)$$ have $$E = 3 \cdot 0.333^2 \approx 0.33$$. So the averaging made $$E$$ smaller.

### The iterative update
The scores that minimize $$E$$ are exactly those where every unlabelled node equals the average of its neighbours. To see this, set the derivative with respect to an unlabelled $$f_i$$ to zero. The term $$(f_i - f_j)^2$$ appears twice in the double sum, once as $$(i, j)$$ and once as $$(j, i)$$, and $$W_{ij} = W_{ji}$$, so the two together cancel the ½. In the second line $$d_i$$ is the sum of the weights of all edges at node $$i$$. The third line solves for $$f_i$$:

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

To update all nodes at once, divide each row of $$W$$ by its sum: $$P = D^{-1} W$$, with $$D$$ the diagonal matrix of the sums $$d_i$$. Each row of $$P$$ then adds up to 1, and $$Pf$$ gives every node the weighted average of its neighbours. Repeat what we did by hand:

$$
f \leftarrow P f, \quad \text{then reset } f_i = y_i \text{ on the labelled nodes} .
$$

Labels flow outward along the edges, a step at a time, which is where the name comes from.

For $$C$$ classes, give each node one score per class. The scores form a matrix $$F$$ with $$n$$ rows and $$C$$ columns. Run the same update on it, and predict for node $$i$$ the class with the largest score $$F_{ic}$$. Figure 1 was computed in this way.

The scores can also be read as probabilities. Imagine a walker who goes from node to node and at node $$i$$ steps to node $$j$$ with probability $$P_{ij}$$, so close neighbours are more likely. Then $$f_i$$ is the probability that a walk starting at $$i$$ reaches a labelled node of class 1 before one of class 0.

### The closed form
We can also compute the final scores directly, without rounds. Number the nodes so that the labelled ones come first, and split $$P$$ and $$f$$ accordingly. The index $$l$$ stands for labelled and $$u$$ for unlabelled, so $$P_{ul}$$ holds the steps from unlabelled to labelled nodes:

$$
P = \begin{pmatrix} P_{ll} & P_{lu} \\ P_{ul} & P_{uu} \end{pmatrix}, \qquad f = \begin{pmatrix} f_l \\ f_u \end{pmatrix} .
$$

At the end, another round changes nothing. So the unlabelled scores already equal the averages of their neighbours, some labelled and some not: $$f_u = P_{ul} f_l + P_{uu} f_u$$. Bring the terms with $$f_u$$ to one side ($$I$$ is the identity matrix) and solve:

$$
(I - P_{uu})\, f_u = P_{ul}\, f_l
$$

$$
f_u = (I - P_{uu})^{-1} P_{ul}\, f_l .
$$

For the four points above, the two conditions are $$f_2 = (1 + f_3)/2$$ and $$f_3 = (f_2 + 0)/2$$. Solving them gives $$f_2 = 2/3$$ and $$f_3 = 1/3$$, the values the rounds were approaching. Along the row the scores fall in equal steps of 1/3 from 1 to 0.

**When it works.** The matrix $$I - P_{uu}$$ can be inverted when every unlabelled node is connected, directly or through other nodes, to some labelled node. The walker then always reaches a label in the end. So the probability $$P_{uu}^t$$ of still being among the unlabelled nodes after $$t$$ steps goes to 0. This is also why the rounds converge to the same solution. A group of points without any connection to a label can get no score.

**Cost.** The direct solution has to solve a system of $$n_u$$ equations, which is slow for a million points. The rounds are much cheaper there, because each point has only a few neighbours. So large graphs use the rounds.

**Label spreading** (Zhou et al. 2004) is a popular variant that lets labelled nodes change too, so it tolerates a few wrong labels. It repeats $$F \leftarrow \alpha S F + (1 - \alpha) Y$$. The matrix $$Y$$ holds the given labels: 1 for the class of a labelled node and 0 everywhere else. So each node takes a share $$\alpha$$ (between 0 and 1) from its neighbours and a share $$1 - \alpha$$ from its own given label. Here $$S = D^{-1/2} W D^{-1/2}$$ divides each weight $$W_{ij}$$ by $$\sqrt{d_i d_j}$$, so that nodes with many edges do not dominate. The scores converge to $$F^* = (1 - \alpha)(I - \alpha S)^{-1} Y$$.

Everything here depends on whether neighbours really share a class. Two photos with similar raw pixels often share only their colours and background. With features from a good pretrained encoder, neighbours usually show the same kind of object. Label propagation on such features trains no network at all, so it is a cheap method to try first and to compare others with.

## Pretraining first
The methods above train on labelled and unlabelled data at the same time, often from random weights. Since about 2020 another way is often more accurate: **first pretrain** on the unlabelled data without any labels ([[Self-Supervised Learning]]), then fine-tune on the few labels ([[Transfer Learning]]). After pretraining, examples of the same class already lie close together in feature space. So a few labels are enough to place the boundary, as in the cluster assumption.

**With images.** SimCLRv2 (Chen et al. 2020) works in three steps:

1. Pretrain a large network on all ImageNet photos without labels.
2. Fine-tune it on 1% or 10% of the labels.
3. Let it predict probabilities for the unlabelled photos, and train a second network, the student, to reproduce them ([[Knowledge Distillation]]). This is a form of self-training.

The authors found that the fewer labels there are, the more a bigger pretrained network helps.

**With text.** The same holds. A pretrained language model that is fine-tuned on a few hundred examples, or only shown a few examples in its input, usually beats a semi-supervised method that starts from random weights.

**Both together.** One can also start from a pretrained backbone and add FixMatch on the unlabelled examples of the target task. But check that this adds anything. Zhang et al. (2025) took large pretrained vision models and fine-tuned a small part of their parameters on the labelled examples alone. This often reached the accuracy of semi-supervised methods.

### Noisy Student
Noisy Student (Xie et al. 2020) applies self-training to a very large set of photos:

1. Train a teacher on the labelled photos of ImageNet.
2. Let it give pseudo-labels to about 300 million unlabelled photos from the web.
3. Train a student, of the same size or larger, on both the real labels and the pseudo-labels. Make its work harder with noise: strong image distortions (RandAugment), dropout, and **stochastic depth**, which skips random layers during training.
4. Make the student the new teacher and go back to step 2.

As in FixMatch, the labels come from clean images and the learning happens on distorted ones. The final network was more accurate on ImageNet than the same architecture trained on the labels alone. The gain was larger on test sets with unusual or damaged images, such as blurred ones. Speech recognition uses the same loop: a model writes down what is said in unlabelled recordings, and the next model is trained on these texts.

## Evaluating semi-supervised methods fairly
The gains in semi-supervised papers can look larger than they are. The gain is measured against a **baseline**, the same network trained on the labelled examples alone. If nobody tunes the baseline carefully, the method looks good by comparison.

Oliver et al. (2018), "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms", tuned the baseline as thoroughly as the methods. Take the Π-model on CIFAR-10 with 4,000 labels. In the original paper the error fell from 34.85% for the baseline to 12.36%, a gain of 22.49 points. Oliver et al. measured 20.26% and 16.37%, a gain of only 3.89 points, mostly because their baseline was much better. They also found that unlabelled photos from classes outside the labelled set can make a method worse than using the labels alone.

To test a method fairly:

- **Keep everything else equal.** Every method and the baseline should use the same labelled examples, the same backbone, and the same amount of training and tuning.
- **A realistic validation set.** If only 250 labels exist, there is no 5,000-image labelled validation set to tune hyperparameters on. A paper that tunes on one has really used 5,250 labels, not 250. Instead, split off a small part of the 250 for validation, or use cross-validation on them ([[Train, Validation and Test Sets]]), and report how the hyperparameters were chosen.
- **Several labelled splits.** With only 25 labels per class, the accuracy changes noticeably with the choice of these 25. Choose the labelled set at random several times, and report the average and the spread of the results ([[Experiments and Statistics]]).
- **Compare against transfer.** Also fine-tune a pretrained model on the same labels. In practice this is the easiest alternative, so a semi-supervised method is worth its effort only if it is more accurate.
- **Test with realistic unlabelled data.** Unlabelled sets with extra classes or a different class balance than the labelled set are normal outside of research datasets. Check that the method is not worse than simply leaving the unlabelled data out.
- **Report the number of labels, not just the percentage.** 1% of ImageNet is still about 13,000 labels. Also report the accuracy with all labels, which shows how much could still be gained.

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

The weak view looks almost like a normal image, so the model is most often right on it, and the pseudo-label is more reliable. To give the same label to a heavily distorted view, the model must learn to ignore the distortion. The other way round, the pseudo-labels would come from the hard images and be wrong more often, and the model would be trained on easy images, where there is less to learn (see [FixMatch](#fixmatch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"Adding unlabelled data cannot hurt: at worst the model ignores it." What is wrong with this?</summary>

The model does not ignore it. Every method assumes something about how the spread of the inputs, $$p(x)$$, is linked to the labels, $$p(y \mid x)$$, for example that the boundary avoids crowded regions, and changes the boundary accordingly. If the true boundary runs through a crowded region, or the unlabelled set contains classes missing from the labelled set or a different class balance, this moves the boundary to the wrong place, and the accuracy can drop below that of a model trained on the labels alone (see [When it cannot help](#when-it-cannot-help)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On a path of five nodes $$1 - 2 - 3 - 4 - 5$$ with unit edge weights, node 1 is labelled $$f_1 = 1$$ and node 5 is labelled $$f_5 = 0$$. What scores does label propagation give nodes 2, 3 and 4?</summary>

Each unlabelled score is the average of its two neighbours, so it lies halfway between them. The scores therefore go from 1 to 0 in four equal steps of 0.25: $$f_2 = 0.75$$, $$f_3 = 0.5$$, $$f_4 = 0.25$$. Check: $$(1 + 0.5)/2 = 0.75$$, $$(0.75 + 0.25)/2 = 0.5$$ and $$(0.5 + 0)/2 = 0.25$$ (see [The iterative update](#the-iterative-update)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have 100 labelled and a million unlabelled product photos, plus a good pretrained image encoder. What should you try first, and what baseline must any semi-supervised method beat?</summary>

Start from the pretrained encoder: a linear probe or fine-tuning on the 100 labels, or label propagation on its features. The accuracy of these simple methods, tuned with care, is the baseline that a semi-supervised method must beat. After that, try adding FixMatch on top of the pretrained encoder. It can raise the accuracy further if the unlabelled photos show the same kinds of products as the labelled ones (see [Pretraining first](#pretraining-first)).

</details>

## Learn more
- [Sohn et al., FixMatch](https://arxiv.org/abs/2001.07685): Figure 1 and Algorithm 1 are the whole method; the ablations on threshold and augmentation are worth reading.
- [Berthelot et al., MixMatch](https://arxiv.org/abs/1905.02249) and [Tarvainen and Valpola, Mean Teacher](https://arxiv.org/abs/1703.01780): sharpening plus MixUp, and the EMA teacher.
- [Xie et al., Self-training with Noisy Student](https://arxiv.org/abs/1911.04252): self-training at scale and why the student must be noised.
- Oliver et al., "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms" (NeurIPS 2018): the evaluation pitfalls above, with experiments.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-12-05-semi-supervised/): the post "Learning with not Enough Data Part 1: Semi-Supervised Learning" surveys consistency, pseudo-labelling and hybrid methods.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Book 1, the chapter on learning with fewer labelled examples (semi-supervised learning, label propagation).
- Zhu, "Semi-Supervised Learning Literature Survey" (2005) and Chapelle, Schölkopf and Zien (eds.), *Semi-Supervised Learning* (2006): the classical assumptions, graph methods and transductive SVMs.
