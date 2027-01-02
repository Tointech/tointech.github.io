---
title: Mutual Information
updated: 2027-01-02
order: 3
tags: [information-theory]
---

> **Why it matters.** Mutual information measures how much knowing one variable tells you about another, in bits. Correlation finds only dependence along a straight line; mutual information finds every kind. It is used to choose the questions in a decision tree, to choose which input variables are worth keeping, and to train networks that recognize which two inputs belong together, such as an image and its caption.

**Builds on:** [[Entropy]] · [[Cross-Entropy and KL Divergence]] · [[Bayes' Theorem]]<br>**Leads to:** [[Decision Trees and Ensembles]] · [[Contrastive Learning]]
{: .nb-path}

Some things tell you about each other. Dark clouds tell you something about rain; the colour of your socks does not. **Mutual information** puts a number on this: it is how much of your uncertainty about one thing disappears, on average, once you see the other. If the two have nothing to do with each other, it is zero.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/mutual-information.svg" alt="" width="120" height="84">
<div markdown="1">

**A room without windows.** You sit in a room without windows and see people come in, some with an umbrella. How much does an umbrella tell you about the weather? And in what kind of town would it tell you nothing at all?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="mutual" data-config='{}'></div>
<figcaption>Press Play. The square is split by the weather (rows) and by who carries an umbrella (blue). The overall share of umbrellas stays at 31% all the time. The bar on the right shows how much of the uncertainty about the weather disappears when you see an umbrella or none.</figcaption>
</figure>

What to notice:

- **Same split in both rows: no information.** If people carry umbrellas equally often on rainy and on dry days, an umbrella tells you nothing.
- **Different splits: information.** In the numbers used in this note, it rains on 30% of days. Umbrellas are seen on 31% of days, and rain and umbrellas together on 24%. So when you see an umbrella, the chance of rain is $$0.24/0.31 \approx 77\%$$.
- **The green part is the mutual information.** In this case it is 0.348 of the 0.881 bits of uncertainty about the weather, about 40%.

The table and the calculation are [further below](#weather-and-umbrellas-in-bits). First: why not simply use correlation?

## Correlation misses dependence

Let $$X$$ be $$-1$$, $$0$$ or $$1$$ with equal probability, and $$Y = X^2$$. Knowing $$X$$ tells you $$Y$$ exactly. Yet their correlation is zero. The mean is $$\mathbb{E}[X] = 0$$, and since $$X^3$$ is also $$-1$$, $$0$$ or $$1$$, $$\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$$. So the covariance $$\mathrm{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X]\,\mathbb{E}[Y]$$ is 0 ([[Expectation and Variance]]). Correlation asks whether $$Y$$ tends to rise, or to fall, along a straight line when $$X$$ rises. Here $$Y$$ first falls and then rises, and the two cancel.

Figure 1 shows the same on other shapes. Each panel gives two scores. The first is r, the usual correlation (also called Pearson's r). The second is MIC, a score between 0 and 1 that is built from mutual information. In the first six panels of the bottom row (a W-shaped curve, two rotated squares, a parabola, an X and a circle) the two variables are dependent, yet r is about zero. MIC is at least 0.2 in all six, while two unrelated variables (the round cloud in the top row) get 0.1. The last panel is different. It shows four clusters, but whatever x is, y falls in the upper or the lower cluster with the same chances. So x and y are independent, and a low score is the correct answer.

<figure class="nb-fig">
<img src="/assets/img/notebook/mutual-information-correlation-vs-mic.png" alt="Twenty-one small scatter plots in three rows, each titled with its Pearson r and MIC. Top row: Gaussian clouds with r from 1 to −1, where MIC falls from 1.0 to 0.1 and back. Middle row: perfect straight lines of different slopes, MIC 1.0 for all except the horizontal line. Bottom row: a W-shaped curve, two rotated squares, a parabola, an X, a circle and four clusters, all with r between −0.0 and 0.1; their MIC is 0.8, 0.2, 0.2, 0.4, 0.4, 0.6 and 0.1." width="680" loading="lazy">
<figcaption>Figure 1. Pearson correlation r against the maximal information coefficient (MIC, a normalized mutual-information score between 0 and 1) on 21 synthetic datasets. Top row: for Gaussian clouds both scores are high when the points lie close to a line and low when they form a round cloud. Bottom row: r is near zero for every shape, while MIC reaches 0.8 for the W-shaped curve and 0.6 for the circle, because knowing x does narrow down y. For the four clusters it does not, and MIC is 0.1, as low as for the round cloud in the top row.
<span class="nb-credit">Source: Kevin P. Murphy (2022), <a href="https://probml.github.io/pml-book/book1.html">Probabilistic Machine Learning: An Introduction</a>, Fig. 6.6. Figure file MIT licence (probml/pml-book).</span></figcaption>
</figure>

We want a measure that is zero exactly when the variables are independent, and that is larger the more one variable tells you about the other, whatever the shape of the relationship. Such a measure can be built from [[Entropy]], the average surprise of a distribution.

## Information as reduced uncertainty

$$H(X)$$ is the uncertainty about $$X$$ before you look at anything. $$H(X \mid Y)$$, the conditional entropy, is the uncertainty that remains after you see $$Y$$, averaged over the values of $$Y$$. The **mutual information** is the difference:

$$
I(X; Y) = H(X) - H(X \mid Y) .
$$

It says by how many bits (with $$\log_2$$; nats with $$\ln$$) your uncertainty about $$X$$ falls, on average, when you see $$Y$$.

The next section shows that you may swap $$X$$ and $$Y$$, so $$I(X; Y)$$ is also $$H(Y) - H(Y \mid X)$$. Use this for the parabola example. $$Y = X^2$$ is 0 with probability $$\tfrac13$$ and 1 with probability $$\tfrac23$$, so $$H(Y) = -\tfrac13 \log_2 \tfrac13 - \tfrac23 \log_2 \tfrac23 \approx 0.918$$ bits. Once you know $$X$$, you know $$Y$$, so $$H(Y \mid X) = 0$$. Therefore $$I(X; Y) = 0.918$$ bits: $$X$$ removes all uncertainty about $$Y$$, even though the correlation is zero.

### It is symmetric

The definition asks what $$Y$$ says about $$X$$. Ask the other way round, what $$X$$ says about $$Y$$, and you get the same number.

To see why, use the chain rule for entropy ([[Entropy]]) both ways round:

$$
H(X, Y) = H(X) + H(Y \mid X) = H(Y) + H(X \mid Y) .
$$

Rearrange the second equality:

$$
H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) .
$$

So $$I(X; Y) = I(Y; X)$$: on average, $$Y$$ tells you as much about $$X$$ as $$X$$ tells you about $$Y$$. There is also a third form. The chain rule says $$H(X \mid Y) = H(X, Y) - H(Y)$$. Put this into the definition $$H(X) - H(X \mid Y)$$:

$$
I(X; Y) = H(X) + H(Y) - H(X, Y),
$$

In words: add the uncertainties of $$X$$ and $$Y$$, and subtract the uncertainty of the pair. What the two have in common was counted twice in the sum, so it is what remains. Figure 2 below shows this as two overlapping circles.

## Weather and umbrellas, in bits

Take the joint table of weather $$W$$ and umbrella $$U$$ used in [[Random Variables and Distributions]] and [[Entropy]]:

| | umbrella | no umbrella | total |
|---|---|---|---|
| rain | 0.24 | 0.06 | 0.30 |
| dry | 0.07 | 0.63 | 0.70 |
| total | 0.31 | 0.69 | 1 |

The [[Entropy]] note computed the uncertainty about the weather: $$H(W) = 0.881$$ bits before you look at umbrellas, and $$H(W \mid U) = 0.533$$ bits, on average, after. So

$$
I(W; U) = 0.881 - 0.533 = 0.348 \text{ bits} .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: do you get the same number starting from the umbrella?</summary>

Now check symmetry from the other side. $$H(U) = H_2(0.31) = 0.893$$ bits. Given rain, the umbrella probability is $$0.24/0.30 = 0.8$$; given dry, it is $$0.07/0.70 = 0.1$$. So

$$
H(U \mid W) = 0.30 \cdot H_2(0.8) + 0.70 \cdot H_2(0.1) = 0.30 \cdot 0.722 + 0.70 \cdot 0.469 = 0.545 \text{ bits},
$$

and $$H(U) - H(U \mid W) = 0.893 - 0.545 = 0.348$$ bits. ✓ Here $$H_2(q) = -q\log_2 q - (1 - q)\log_2(1 - q)$$ is the binary entropy. Finally, $$H(W) + H(U) - H(W, U) = 0.881 + 0.893 - 1.426 = 0.348$$, with $$H(W, U) = 1.426$$ the entropy of the four cells.

</details>

<figure class="nb-fig">
<svg viewBox="0 0 520 280" width="520" role="img" aria-label="Venn diagram: two overlapping circles H(X) and H(Y); the overlap is the mutual information, the rest of each circle is a conditional entropy, the union is the joint entropy">
<circle class="f1" fill-opacity="0.18" cx="200" cy="140" r="100"/>
<circle class="f2" fill-opacity="0.18" cx="320" cy="140" r="100"/>
<circle class="c1 thick" cx="200" cy="140" r="100"/>
<circle class="c2 thick" cx="320" cy="140" r="100"/>
<text class="tb tc" x="150" y="134">H(W ∣ U)</text>
<text class="ts tc" x="150" y="152">0.533</text>
<text class="tb tc" x="260" y="134">I(W; U)</text>
<text class="ts tc" x="260" y="152">0.348</text>
<text class="tb tc" x="370" y="134">H(U ∣ W)</text>
<text class="ts tc" x="370" y="152">0.545</text>
<text class="t tc" x="150" y="28">H(W) = 0.881</text>
<text class="t tc" x="370" y="28">H(U) = 0.893</text>
<line class="ax" x1="100" y1="262" x2="420" y2="262"/>
<line class="ax" x1="100" y1="256" x2="100" y2="268"/>
<line class="ax" x1="420" y1="256" x2="420" y2="268"/>
<text class="t tc" x="260" y="256">H(W, U) = 1.426 bits</text>
</svg>
<figcaption>Figure 2. The information diagram for weather W and umbrella U, in bits. Each circle is an entropy; the overlap is the mutual information I(W; U) = 0.348; the parts outside the overlap are the conditional entropies; the union is the joint entropy 1.426. For example, the left circle has the area 0.881 = 0.533 + 0.348. (With three variables, such a picture can need negative areas, so it works only for two.)</figcaption>
</figure>

## Mutual information is a KL divergence

There is a second way to see the same number. If $$X$$ and $$Y$$ were independent, the probability of each pair would be the product $$p(x)\,p(y)$$ of the two separate (marginal) probabilities. Mutual information measures how far the true joint distribution $$p(x, y)$$ is from this product, using the KL divergence of the note [[Cross-Entropy and KL Divergence]]:

$$
I(X; Y) = \mathrm{KL}\big(p(x, y) \,\Vert\, p(x)\, p(y)\big) = \sum_{x, y} p(x, y) \log \frac{p(x, y)}{p(x)\, p(y)} .
$$

In the figure at the top, this compares the current square with the one in which both rows are split at the same place, where the umbrella says nothing.

**The umbrella table, cell by cell.** Under independence the cells would be $$0.30 \cdot 0.31 = 0.093$$, $$0.30 \cdot 0.69 = 0.207$$, $$0.70 \cdot 0.31 = 0.217$$ and $$0.70 \cdot 0.69 = 0.483$$. Each cell contributes $$p \log_2(p / p_{\text{indep}})$$, where $$p$$ is the true probability and $$p_{\text{indep}}$$ the one under independence. For rain with an umbrella this is $$0.24 \log_2(0.24/0.093) \approx 0.24 \cdot 1.368 \approx 0.328$$. All four:

| cell | p | if independent | contribution (bits) |
|---|---|---|---|
| rain, umbrella | 0.24 | 0.093 | +0.328 |
| rain, no umbrella | 0.06 | 0.207 | −0.107 |
| dry, umbrella | 0.07 | 0.217 | −0.114 |
| dry, no umbrella | 0.63 | 0.483 | +0.241 |

They sum to $$0.348$$ bits. This is the same number as before. In two cells, umbrella and weather fit together (rain with umbrella, dry without). These are more common than independence predicts, so their terms are positive. The other two cells are less common, so their terms are negative.

**Derivation.** The two definitions always agree. Start from $$H(X) - H(X \mid Y)$$ and write both as expectations over the joint distribution:

$$
H(X) - H(X \mid Y) = \mathbb{E}\big[-\log p(X)\big] - \mathbb{E}\big[-\log p(X \mid Y)\big] = \mathbb{E}\left[\log \frac{p(X \mid Y)}{p(X)}\right] .
$$

Multiply top and bottom inside the log by $$p(Y)$$ and use $$p(x \mid y)\, p(y) = p(x, y)$$:

$$
= \mathbb{E}\left[\log \frac{p(X, Y)}{p(X)\, p(Y)}\right] = \mathrm{KL}\big(p(x, y) \,\Vert\, p(x)\, p(y)\big) .
$$

Three facts follow from this and from the properties of [[KL Divergence]].

- $$I(X; Y) \ge 0$$, because KL is never negative. This also means $$H(X \mid Y) \le H(X)$$: knowing $$Y$$ never increases the uncertainty about $$X$$ *on average*. (One particular observation can. If a dark sky raises the chance of rain from 10% to 50%, you are less sure than before.)
- $$I(X; Y) = 0$$ exactly when $$p(x, y) = p(x)\, p(y)$$ everywhere, i.e. when $$X$$ and $$Y$$ are independent. This is the property correlation lacks.
- The log ratio $$\log \frac{p(x, y)}{p(x) p(y)}$$ for one pair of values is the **pointwise mutual information** (PMI). Mutual information is its average over all pairs. The PMI of a single pair can be negative, as it is for the two cells of the table with negative terms, but the average cannot.

## Properties worth knowing

- **Bounds.** $$0 \le I(X; Y) \le \min\big(H(X), H(Y)\big)$$ for discrete variables. The upper bound holds because $$I$$ is $$H(X)$$ minus a conditional entropy, which cannot be negative, and the same for $$H(Y)$$. So nothing can tell you more about $$X$$ than the uncertainty you had. Only $$X$$ itself always tells you everything: $$I(X; X) = H(X)$$.
- **Invariance.** If you rename the values of $$X$$ or $$Y$$, so that different values keep different names, $$I$$ does not change. For example, a temperature in Celsius tells you exactly as much as the same temperature in Fahrenheit.
- **Data processing inequality.** If $$Z$$ is computed from $$Y$$ alone, without looking at $$X$$, then $$I(X; Z) \le I(X; Y)$$. This situation is called a Markov chain and written $$X \to Y \to Z$$. Let $$X$$ be the label of an image (cat or dog), $$Y$$ the image, and $$Z$$ the numbers that a network computes from it. These numbers cannot contain more information about the label than the image does. Every layer of the network can only keep this information or lose some.
- **Continuous variables.** Replace sums by integrals. The entropy of a density can be negative and depends on the units ([[Entropy]]), but mutual information cannot be negative and does not depend on the units. If $$X$$ and $$Y$$ are jointly [[Gaussian]] with correlation $$\rho$$, then

$$
I(X; Y) = -\tfrac12 \log\big(1 - \rho^2\big),
$$

which is $$0$$ at $$\rho = 0$$ and grows without bound as $$\lvert\rho\rvert \to 1$$. At $$\rho = 0.9$$ it is $$-\tfrac12 \log_2(1 - 0.81) = -\tfrac12 \log_2 0.19 \approx 1.20$$ bits. So for Gaussians you can compute the mutual information from the correlation alone. For other distributions you cannot, as the parabola showed.

### Conditional mutual information and the chain rule

How much does $$Y$$ tell you about $$X$$ once you already know $$Z$$? That is the **conditional mutual information**. It is the same difference as before, with $$Z$$ known in both terms:

$$
I(X; Y \mid Z) = H(X \mid Z) - H(X \mid Y, Z) .
$$

Knowing $$Z$$ can lower the information or raise it:

- **Lower.** Two people carry umbrellas only because of the rain. Seeing one umbrella tells you something about the other. Once you know the weather, it tells you nothing more.
- **Higher.** Let $$X$$ and $$Y$$ be two fair coin flips, and let $$Z$$ say whether they differ. On its own, $$Y$$ tells you nothing about $$X$$, so $$I(X; Y) = 0$$. Now suppose you know that they differ. You are still unsure about $$X$$, so $$H(X \mid Z) = 1$$ bit. But if you then see that $$Y$$ is heads, $$X$$ must be tails, so $$H(X \mid Y, Z) = 0$$. Therefore $$I(X; Y \mid Z) = 1$$ bit.

The second case matters when you choose which input variables (features) to keep for a model. Suppose the label is $$Z$$, whether the two coins differ, and the features are $$X$$ and $$Y$$. Each feature alone has mutual information 0 with the label, so a method that scores them one at a time would throw both away. Together they determine the label.

**The chain rule.** What $$Y$$ and $$Z$$ tell you together is what the first one tells you, plus what the second one adds. You may look at either of them first:

$$
I(X; Y, Z) = I(X; Z) + I(X; Y \mid Z) = I(X; Y) + I(X; Z \mid Y) .
$$

**Why processing cannot add information.** The chain rule also proves the data processing inequality from the list above:

1. If $$Z$$ is computed from $$Y$$ alone, then once you know $$Y$$, seeing $$Z$$ tells you nothing new about $$X$$: $$I(X; Z \mid Y) = 0$$.
2. The two expansions above then give $$I(X; Y) = I(X; Z) + I(X; Y \mid Z)$$.
3. The last term is never negative, so $$I(X; Y) \ge I(X; Z)$$.

## Information gain in decision trees

A [[Decision Trees and Ensembles|decision tree]] predicts a label, for example "will repay the loan" or not, by asking questions about an example one after another. During training, each point where a question is asked, called a node, holds some of the training examples. The question splits these into groups, the children. The tree chooses the question with the largest **information gain**, the drop in the entropy of the labels. Here $$n$$ is the number of examples at the node and $$n_c$$ the number in child $$c$$:

$$
\text{gain} = H(\text{label}) - \sum_{\text{children } c} \frac{n_c}{n}\, H(\text{label in } c) .
$$

The sum is the average entropy of the children, weighted by their size. This is the conditional entropy $$H(\text{label} \mid \text{split})$$, where probabilities are the shares of the examples at the node. So the information gain is the mutual information $$I(\text{split}; \text{label})$$.

**Example.** A node holds 10 examples, 5 positive and 5 negative: $$H = 1$$ bit. A split sends 5 examples left (4 positive, 1 negative) and 5 right (1 positive, 4 negative). In both children, 4 of 5 examples have the same label, so each has entropy $$H_2(0.8) = -0.8 \log_2 0.8 - 0.2 \log_2 0.2 = 0.722$$ bits. The gain is $$1 - 0.722 = 0.278$$ bits. A perfect split would gain the full 1 bit; a useless one, whose children keep the 50/50 mix, gains 0.

Information gain has a known weakness. Suppose one of the features is a customer number. Splitting by it puts every example into its own group, where the label is certain, so the gain is the largest possible. But the customer number says nothing about new customers. The tree algorithm C4.5 therefore uses the **gain ratio**: it divides the gain by the entropy of the split itself, which is large when there are many small groups.

## The InfoNCE bound

For the umbrella, a table of four probabilities was enough. For an image and its caption there is no such table: almost every image occurs only once, so you cannot count how often a pair occurs. [[Contrastive Learning]] avoids the problem. It trains a network on a classification task, and the loss on this task gives a lower bound for the mutual information.

**The task.** Find the true partner of $$x$$ among $$N$$ candidates.

1. Draw a pair $$(x, y)$$ from the joint distribution, for example an image and its caption. Here $$y$$ is the true partner of $$x$$.
2. Draw $$N - 1$$ other candidates $$y_j$$ from the marginal $$p(y)$$, that is, without looking at $$x$$: captions of other images.
3. Give every candidate a positive score $$f(x, y)$$. The scoring function $$f$$ is called a **critic**. In practice a network turns each input into a vector, its embedding, and the score is $$\exp(\text{similarity}/\tau)$$ of the two embeddings, where $$\tau$$ is a positive constant called the temperature. The similarity is a number that is large when the two vectors point in similar directions ([[Cosine Similarity]]), and the exponential makes the score positive.
4. Divide each score by the sum of all $$N$$ scores. This gives a probability for each candidate.

The loss is the cross-entropy of picking the true partner:

$$
\mathcal{L}_{\text{InfoNCE}} = -\,\mathbb{E}\left[\log \frac{f(x, y)}{f(x, y) + \sum_{j=1}^{N-1} f(x, y_j)}\right] .
$$

**A small example.** Take $$N = 4$$ candidates. The critic gives the true partner a score of 6, and the others 1, 0.5 and 0.5. The scores sum to 8, so the true partner gets probability $$6/8 = 0.75$$ and the loss is $$-\ln 0.75 \approx 0.29$$ nats. A critic that only guesses gives each candidate probability $$1/4$$, and its loss is $$\ln 4 \approx 1.39$$ nats.

**The bound.** A critic that only guesses has the loss $$\log N$$. If $$x$$ told you nothing about $$y$$, no critic could do better on average. So a loss below $$\log N$$ shows that there is mutual information, at least as much as the difference. This result comes from van den Oord et al., in a paper on a method called CPC:

$$
I(X; Y) \ge \log N - \mathcal{L}_{\text{InfoNCE}} .
$$

If 0.29 were the average loss over many such draws, the mutual information would be at least $$1.39 - 0.29 = 1.10$$ nats.

**Why it holds: the idea.**

1. A good critic should score a candidate by how much more likely it is as the partner of $$x$$ than by chance. The best critic is proportional to exactly this ratio, $$p(y \mid x)/p(y) = p(x, y)/(p(x) p(y))$$. Its logarithm is the PMI from above. In the umbrella table, seeing an umbrella gives rain the ratio $$0.24/0.093 \approx 2.58$$ and dry weather the ratio $$0.07/0.217 \approx 0.32$$.
2. If the variables are independent, every ratio is exactly 1. No candidate stands out, the loss is $$\log N$$, and the bound says only that $$I(X; Y) \ge 0$$.
3. If the variables depend strongly on each other, the true partner's ratio is large and the loss is small.

(The derivation in the CPC paper uses an approximation. Poole et al. (2019) showed that the bound also holds without it. The proof below is exact and holds for any critic.)

<details class="nb-more" markdown="1">
<summary markdown="span">The proof for any critic</summary>

**Proof.** Call the true partner $$y_1$$ and the others $$y_2, \dots, y_N$$. Given $$x$$, the candidates really have density $$p(y_1 \mid x) \prod_{j \ge 2} p(y_j)$$. Use the critic to define a second density $$q$$ over the candidates, to compare with the real one:

$$
q(y_1, \dots, y_N \mid x) = \prod_{j=1}^{N} p(y_j) \cdot \frac{N f(x, y_1)}{\sum_{j=1}^{N} f(x, y_j)} .
$$

It integrates to 1: when all $$y_j$$ are drawn from $$p(y)$$, the $$N$$ fractions $$f(x, y_i)/\sum_j f(x, y_j)$$ have the same average and sum to 1, so each averages $$1/N$$. The KL divergence from the true density to $$q$$ is nonnegative, and the factors $$p(y_j)$$ with $$j \ge 2$$ cancel:

$$
0 \le \mathbb{E}\left[\log \frac{p(y_1 \mid x)}{p(y_1)}\right] - \mathbb{E}\left[\log \frac{N f(x, y_1)}{\sum_j f(x, y_j)}\right] = I(X; Y) - \big(\log N - \mathcal{L}_{\text{InfoNCE}}\big) .
$$

</details>

**What it implies.**

- **More wrong candidates raise the limit.** The loss is never below 0, so the bound can never show more than $$\log N$$ nats. With $$N = 256$$ candidates the limit is $$\ln 256 = 5.55$$ nats. SimCLR, a method for images, takes 8192 images at a time and makes two changed versions of each, for example with different crops. That gives 16,384 versions, so each one has $$N = 16{,}383$$ candidates and the limit is $$\ln 16{,}383 = 9.70$$ nats. This is one reason why contrastive methods use many wrong candidates, which are called **negatives**.
- **It does not measure large values.** If the true mutual information (MI) is 20 nats and $$N = 256$$, the bound still says at most 5.55. So InfoNCE is useful as a loss for training a network, but not for measuring a large MI.
- **A higher MI does not always give better representations.** A representation is the vector that a network computes from an input, to be used for other tasks. By the invariance above, scrambling this vector in a way that can be undone does not change its MI. But a simple classifier may no longer be able to use it. So how useful the vector is also depends on other choices: the network, the way the inputs are changed, and the critic.

### Measuring it is harder than raising it

<figure class="nb-fig">
<svg viewBox="0 0 560 335" width="560" role="img" aria-label="Estimated against true mutual information from 0 to 12 nats: curves for N = 16, 256 and 4096 leave the diagonal and flatten below horizontal dashed lines at log N">
<line class="ax" x1="60" y1="290" x2="454" y2="290"/>
<line class="ax" x1="60" y1="290" x2="60" y2="20"/>
<text class="ts tc" x="60" y="306">0</text>
<text class="ts" text-anchor="end" x="52" y="294">0</text>
<text class="ts tc" x="124" y="306">2</text>
<text class="ts" text-anchor="end" x="52" y="250">2</text>
<text class="ts tc" x="188" y="306">4</text>
<text class="ts" text-anchor="end" x="52" y="206">4</text>
<text class="ts tc" x="252" y="306">6</text>
<text class="ts" text-anchor="end" x="52" y="162">6</text>
<text class="ts tc" x="316" y="306">8</text>
<text class="ts" text-anchor="end" x="52" y="118">8</text>
<text class="ts tc" x="380" y="306">10</text>
<text class="ts" text-anchor="end" x="52" y="74">10</text>
<text class="ts tc" x="444" y="306">12</text>
<text class="ts" text-anchor="end" x="52" y="30">12</text>
<line class="cm dash" x1="60" y1="290" x2="444" y2="26"/>
<text class="ts" text-anchor="end" x="386" y="50">estimate = truth</text>
<line class="c1 thin dash" x1="60" y1="229.0" x2="444" y2="229.0"/>
<path class="c1 thick" d="M60.0,290.0 L92.0,271.3 L124.0,256.5 L156.0,246.0 L188.0,239.4 L220.0,234.9 L252.0,232.3 L284.0,230.7 L316.0,229.9 L348.0,229.4 L380.0,229.2 L412.0,229.1 L444.0,229.1"/>
<text class="f1" font-size="12" x="452" y="233">N = 16</text>
<line class="c2 thin dash" x1="60" y1="168.0" x2="444" y2="168.0"/>
<path class="c2 thick" d="M60.0,290.0 L92.0,268.3 L124.0,247.4 L156.0,228.5 L188.0,211.8 L220.0,198.3 L252.0,188.6 L284.0,181.0 L316.0,175.7 L348.0,172.7 L380.0,170.5 L412.0,169.3 L444.0,168.6"/>
<text class="f2" font-size="12" x="452" y="172">N = 256</text>
<line class="c3 thin dash" x1="60" y1="107.0" x2="444" y2="107.0"/>
<path class="c3 thick" d="M60.0,290.0 L92.0,267.9 L124.0,245.8 L156.0,224.9 L188.0,204.4 L220.0,184.2 L252.0,166.3 L284.0,150.8 L316.0,138.3 L348.0,129.0 L380.0,121.1 L412.0,115.9 L444.0,112.1"/>
<text class="f3" font-size="12" x="452" y="111">N = 4096</text>
<text class="t tc" x="250" y="328">true mutual information (nats)</text>
<text class="tb" x="70" y="22">InfoNCE estimate (nats)</text>
</svg>
<figcaption>Figure 3. The limit log N in a simulation. The data are pairs of correlated Gaussian vectors with 20 entries, for which the true mutual information is known, and the critic is the best possible one. The estimates (solid) follow the truth while it is small, then flatten under log N (dashed): 2.8 nats for N = 16, 5.5 for 256 and 8.3 for 4096. Since the critic is the best possible, the error comes only from N.</figcaption>
</figure>

Figure 3 shows the effect of this limit on a measurement: with $$N = 16$$, a true value of 12 nats looks like less than 2.8. Other bounds have no $$\log N$$ in them, such as the one used by a method called MINE (Belghazi et al., 2018). Their problem is noise. They contain an average of exponentials, in which a few rare and very large values decide the result. Even with the best critic, the variance of that average over $$n$$ samples grows at least like $$e^{I}/n$$, where $$I$$ is the true mutual information in nats (Song and Ermon, 2020). For $$I = 10$$, $$e^{10} \approx 22{,}000$$, so you need far more than 22,000 samples to keep this variance small.

McAllester and Stratos (2020) proved that every method has a limit of this kind. Take any method that promises a lower bound that is correct with 99% probability, *whatever the distribution*. From $$N \ge 50$$ samples it will, with probability at least 0.96, report no more than $$2 \ln N + 5$$ nats. For a million samples this is $$2 \cdot 13.8 + 5 \approx 33$$ nats. The reason: there may be a rare event, with probability around $$1/N$$, that makes the true value small, and the sample would probably not contain it. A method that is careful enough for this case cannot report a large value.

So if a network gives you an estimate of mutual information from such a bound, read it as "at least about this much", not as the true value. Test the method first on artificial data where the answer is known. To claim a large value, you need to assume something about the distribution, for example that it is Gaussian.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Binary $$X, Y$$ have $$p(0, 0) = p(0, 1) = 0.25$$, $$p(1, 0) = 0$$ and $$p(1, 1) = 0.5$$. Compute $$I(X; Y)$$ in bits.</summary>

$$P(Y = 1) = 0.75$$, so $$H(Y) = H_2(0.75) \approx 0.811$$ bits. Given $$X = 0$$, $$Y$$ is a fair coin (1 bit); given $$X = 1$$, $$Y = 1$$ for sure (0 bits). So $$H(Y \mid X) = 0.5 \cdot 1 + 0.5 \cdot 0 = 0.5$$ and $$I = 0.811 - 0.5 = 0.311$$ bits. The other side, $$H(X) - H(X \mid Y) = 1 - 0.75\, H_2(\tfrac13) \approx 1 - 0.689$$, gives the same: $$Y = 1$$ happens 75% of the time, and then $$X = 0$$ has probability $$0.25/0.75 = \tfrac13$$. When $$Y = 0$$, $$X$$ is certainly 0.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ is uniform on $$\{-2, -1, 1, 2\}$$ and $$Y = \lvert X \rvert$$. What are their correlation and their mutual information?</summary>

The correlation is 0: $$\mathbb{E}[X] = 0$$ and $$\mathbb{E}[X \lvert X \rvert] = 0$$ by symmetry. But $$Y$$ is a function of $$X$$, so $$H(Y \mid X) = 0$$ and $$I(X; Y) = H(Y) = 1$$ bit ($$Y$$ is 1 or 2 with equal probability). Zero correlation does not mean independence.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Can a deep layer of a trained network carry more information about the label than the raw input does?</summary>

No. The layer is computed from the input alone, so label → input → layer is a Markov chain and the data processing inequality gives $$I(\text{label}; \text{layer}) \le I(\text{label}; \text{input})$$. Layers can make the information easier to use, for example so that a straight line separates the classes, but they cannot create it.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You change a temperature feature from Celsius to Fahrenheit. What happens to its mutual information with the label, and to a covariance with the label?</summary>

The mutual information is unchanged, because a one-to-one relabeling of values does not change any of the probabilities involved. The covariance is multiplied by $$9/5$$, because it depends on units; only the correlation, which divides the units out, stays the same.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A contrastive model trained with $$N = 1024$$ candidates per anchor reaches an InfoNCE loss of 2.0 nats. (The anchor is the input $$x$$ whose partner is searched.) What does this loss tell you about the mutual information, and what is the most that such a loss could ever show?</summary>

$$I(X; Y) \ge \ln 1024 - 2.0 \approx 6.93 - 2.0 = 4.93$$ nats. Since the loss cannot go below 0, the bound can never show more than $$\ln 1024 \approx 6.93$$ nats, however strongly the two variables depend on each other (see [The InfoNCE bound](#the-infonce-bound)).

</details>

## Learn more

- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, ch. 6 (Information theory), the section on mutual information.
- [Deep Learning: Foundations and Concepts (Bishop & Bishop)](https://www.bishopbook.com/): ch. 2 (Probabilities), the information theory section on conditional entropy and mutual information.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2021-05-31-contrastive/): the post "Contrastive Representation Learning", for InfoNCE and its link to mutual information. The bound itself is derived in section 2.3 of the [CPC paper](https://arxiv.org/abs/1807.03748).
- Poole et al. (2019), [On Variational Bounds of Mutual Information](https://arxiv.org/abs/1905.06922): the bounds on one map, and the trade between bias and variance.
- McAllester and Stratos (2020), [Formal Limitations on the Measurement of Mutual Information](https://arxiv.org/abs/1811.04251): why large values cannot be certified; see also Belghazi et al., [MINE](https://arxiv.org/abs/1801.04062), and Song and Ermon, [Understanding the Limitations of Variational Mutual Information Estimators](https://arxiv.org/abs/1910.06222).
