---
title: Decision Trees and Ensembles
updated: 2027-01-01
order: 6
tags: [supervised]
aliases: [Decision Trees, Random Forests]
---

> **Why it matters.** Trees split the input space with simple yes/no questions, handle mixed feature types without scaling, and are easy to read. Added up one after another (gradient boosting), they remain among the strongest models for tabular data; averaged (random forests), they make a quick baseline.

**Builds on:** [[Entropy]] · [[Overfitting and Generalization]] · [[Loss Functions]]<br>**Leads to:** [[Gradient Descent]] · [[Neural Networks]]
{: .nb-path}

## Twenty questions about the input

A doctor triaging a patient asks a few yes/no questions: "Is the temperature above 38 °C? If so, is the patient older than 65?" Each answer narrows the possibilities until a decision is obvious. A **decision tree** learns such a sequence of questions from data.

Each internal node tests one feature against a threshold, $$x_j < s$$; each branch leads to another node or to a **leaf**. To predict, start at the root, follow the answers down to a leaf, and output what the training examples in that leaf say: the majority class for classification, the mean target for regression (a class-probability estimate is the fraction of each class in the leaf).

Geometrically, each test cuts the current region of feature space with an axis-aligned line (a hyperplane in more dimensions), so a tree partitions the space into rectangles $$R_1, \dots, R_M$$ and predicts a constant in each:

$$
f(x) = \sum_{m=1}^{M} c_m \,[x \in R_m],
$$

where $$[x \in R_m]$$ is 1 if $$x$$ falls in region $$R_m$$ and 0 otherwise, and $$c_m$$ is the leaf's prediction.

<figure class="nb-fig">
<svg viewBox="0 0 580 270" width="580" role="img" aria-label="A depth-2 decision tree and the four axis-aligned rectangles it carves out of a two-dimensional feature space">
<line class="ax" x1="140" y1="52" x2="70" y2="118"/>
<text class="ts" x="81" y="85">yes</text>
<line class="ax" x1="140" y1="52" x2="210" y2="118"/>
<text class="ts" x="181" y="85">no</text>
<line class="ax" x1="70" y1="144" x2="35" y2="208"/>
<text class="ts" x="28" y="176">yes</text>
<line class="ax" x1="70" y1="144" x2="105" y2="208"/>
<text class="ts" x="94" y="176">no</text>
<line class="ax" x1="210" y1="144" x2="175" y2="208"/>
<text class="ts" x="168" y="176">yes</text>
<line class="ax" x1="210" y1="144" x2="245" y2="208"/>
<text class="ts" x="234" y="176">no</text>
<rect class="fb" x="98" y="26" width="84" height="26" rx="5"/><rect class="cm" x="98" y="26" width="84" height="26" rx="5"/><text class="t tc" x="140" y="44">x₁ &lt; 3 ?</text>
<rect class="fb" x="28" y="118" width="84" height="26" rx="5"/><rect class="cm" x="28" y="118" width="84" height="26" rx="5"/><text class="t tc" x="70" y="136">x₂ &lt; 2 ?</text>
<rect class="fb" x="168" y="118" width="84" height="26" rx="5"/><rect class="cm" x="168" y="118" width="84" height="26" rx="5"/><text class="t tc" x="210" y="136">x₂ &lt; 4 ?</text>
<rect class="f2" x="9" y="207" width="52" height="24" rx="4" fill-opacity="0.8"/><text class="t tc" x="35" y="224">R1</text>
<rect class="f1" x="79" y="207" width="52" height="24" rx="4" fill-opacity="0.8"/><text class="t tc" x="105" y="224">R2</text>
<rect class="f1" x="149" y="207" width="52" height="24" rx="4" fill-opacity="0.8"/><text class="t tc" x="175" y="224">R3</text>
<rect class="f2" x="219" y="207" width="52" height="24" rx="4" fill-opacity="0.8"/><text class="t tc" x="245" y="224">R4</text>
<rect class="f2" x="330" y="165" width="114" height="70" fill-opacity="0.15"/>
<text class="tb tc" x="387" y="205">R1</text>
<rect class="f1" x="330" y="25" width="114" height="140" fill-opacity="0.15"/>
<text class="tb tc" x="387" y="100">R2</text>
<rect class="f1" x="444" y="95" width="114" height="140" fill-opacity="0.15"/>
<text class="tb tc" x="501" y="170">R3</text>
<rect class="f2" x="444" y="25" width="114" height="70" fill-opacity="0.15"/>
<text class="tb tc" x="501" y="65">R4</text>
<circle class="f2" cx="357" cy="214" r="4"/>
<circle class="f2" cx="391" cy="190" r="4"/>
<circle class="f2" cx="421" cy="218" r="4"/>
<circle class="f2" cx="482" cy="67" r="4"/>
<circle class="f2" cx="531" cy="46" r="4"/>
<circle class="f2" cx="509" cy="81" r="4"/>
<circle class="f2" cx="364" cy="182" r="4"/>
<circle class="f1" cx="360" cy="126" r="4"/>
<circle class="f1" cx="402" cy="74" r="4"/>
<circle class="f1" cx="425" cy="137" r="4"/>
<circle class="f1" cx="376" cy="53" r="4"/>
<circle class="f1" cx="474" cy="193" r="4"/>
<circle class="f1" cx="524" cy="144" r="4"/>
<circle class="f1" cx="497" cy="120" r="4"/>
<circle class="f1" cx="539" cy="210" r="4"/>
<circle class="f1" cx="414" cy="98" r="4"/>
<line class="c3 thick" x1="444" y1="235" x2="444" y2="25"/>
<line class="c3" x1="330" y1="165" x2="444" y2="165"/>
<line class="c3" x1="444" y1="95" x2="558" y2="95"/>
<line class="ax" x1="330" y1="235" x2="558" y2="235"/><line class="ax" x1="330" y1="235" x2="330" y2="25"/>
<text class="ts tc" x="330" y="249">0</text>
<text class="ts" x="318" y="169">2</text>
<text class="ts tc" x="444" y="249">3</text>
<text class="ts" x="318" y="99">4</text>
<text class="ts tc" x="558" y="249">6</text>
<text class="ts" x="318" y="29">6</text>
<text class="ts" x="544" y="263">x₁</text><text class="ts" x="316" y="13">x₂</text>
</svg>
<figcaption>Figure 1. A depth-2 tree (left) and the partition it carves (right). The root's test x₁ &lt; 3 is the thick vertical line; each child then splits its own half at a different height of x₂. Four leaves, four rectangles, one constant prediction (orange or blue) in each. Every boundary is parallel to an axis.</figcaption>
</figure>

Because a split only asks "is $$x_j$$ below $$s$$?", trees need no feature scaling: any monotone transformation of a feature (log, standardization, ranks) gives the same tree. They mix numerical and categorical features naturally, and a small tree can be read and checked by a person. The price of axis-aligned cuts: a diagonal boundary such as $$x_1 = x_2$$ must be approximated by a staircase of many small rectangles.

## Choosing a split

Finding the best tree of a given size is computationally intractable (the problem is NP-hard), so trees are grown **greedily**: at each node, try every feature $$j$$ and every threshold $$s$$, and keep the split that makes the two children as **pure** as possible. For a numerical feature only the midpoints between consecutive sorted values matter, so after sorting, all $$n - 1$$ candidate thresholds can be scored in one pass.

Purity is measured by an **impurity** function of the class proportions $$p_1, \dots, p_K$$ in a node:

- **Gini impurity**: $$G = \sum_k p_k (1 - p_k) = 1 - \sum_k p_k^2$$, the probability that two examples drawn at random from the node have different classes.
- **[[Entropy]]**: $$H = -\sum_k p_k \log_2 p_k$$, in bits.

Both are 0 for a pure node and largest when the classes are evenly mixed (for two classes: $$G = 0.5$$, $$H = 1$$ bit). A split sends $$n_L$$ of the node's $$n$$ examples left and $$n_R$$ right, and the quality of the split is the **impurity decrease**

$$
\Delta = I(\text{parent}) - \frac{n_L}{n}\, I(\text{left}) - \frac{n_R}{n}\, I(\text{right}),
$$

with $$I$$ either $$G$$ or $$H$$. The children are weighted by their size, so splitting a single example off a large mixed node gains almost nothing. With entropy, $$\Delta$$ is the **information gain**: the [[Mutual Information|mutual information]] between the split and the label, the number of bits the answer tells you about the class.

### Information gain on eight examples

A node holds 8 examples, 4 positive and 4 negative, so $$G = 0.5$$ and $$H = 1$$ bit. Two candidate splits:

- **Split A** sends (3+, 1−) left and (1+, 3−) right.
- **Split B** sends (4+, 2−) left and (0+, 2−) right.

Split A. Each child has proportions $$(0.75, 0.25)$$:

$$
G = 1 - 0.75^2 - 0.25^2 = 0.375, \qquad H = -0.75 \log_2 0.75 - 0.25 \log_2 0.25 = 0.811 .
$$

Both children have weight $$4/8$$, so $$\Delta_G = 0.5 - 0.375 = 0.125$$ and the information gain is $$1 - 0.811 = 0.189$$ bits.

Split B. The left child has proportions $$(2/3, 1/3)$$: $$G = 1 - 4/9 - 1/9 = 0.444$$ and $$H = 0.918$$ bits. The right child is pure: $$G = H = 0$$. With weights $$6/8$$ and $$2/8$$:

$$
\Delta_G = 0.5 - \tfrac{6}{8} \times 0.444 = 0.167, \qquad \text{gain} = 1 - \tfrac{6}{8} \times 0.918 = 0.311 \text{ bits}.
$$

Split B wins under both criteria. In practice Gini and entropy almost always pick the same split; Gini is the default in many libraries because it needs no logarithm.

### Why not just count mistakes?

The obvious impurity is the **misclassification rate** $$1 - \max_k p_k$$, the share of examples that are not in the node's majority class. On the example above it fails: Split A misclassifies $$1 + 1 = 2$$ of 8 examples and Split B $$2 + 0 = 2$$ of 8, the same 0.25, and the parent misclassifies 4 of 8, so both splits show the same decrease. Yet Split B is clearly more useful: it produces a pure leaf and leaves one node to refine further.

It can even see no progress at all. Take a node with 8 positives and 2 negatives, and a split that sends (4+, 0−) left and (4+, 2−) right. The left child is pure, which is real progress. But both children still predict positive, so the same 2 examples are wrong before and after:

| Impurity | Parent | Left, weight 4/10 | Right, weight 6/10 | Decrease |
| --- | --- | --- | --- | --- |
| Misclassification | 0.2 | 0 | 0.333 | $$0.2 - 0.6 \times 0.333 = 0$$ |
| Gini | 0.32 | 0 | 0.444 | $$0.32 - 0.6 \times 0.444 = 0.053$$ |

The difference comes from the shape of each function when you plot it against the share of positives. The parent's share, 0.8 here, is the weighted average of the children's shares, 1 and 0.667.

- The misclassification rate is a straight line on each side of 0.5. If both children are on the same side, averaging two points of a straight line gives a point on the same line, so the average impurity equals the parent's and the decrease is 0.
- Gini and entropy are curves that bend downward everywhere (*strictly concave*). Averaging two different points of such a curve always gives a point below the curve; this fact is called Jensen's inequality. So any split that changes the proportions at all lowers the weighted impurity, and splits that push proportions toward 0 or 1 are rewarded most.

### Regression trees

For a real-valued target, the leaf predicts the mean $$\bar y$$ of its examples, and the impurity is the squared error around it, $$\sum_{i \in \text{node}} (y_i - \bar y)^2$$. The best split is the one that most reduces the total squared error of the two children: a [[Loss Functions|squared loss]] minimized one split at a time.

Each leaf predicts one constant, so a regression tree is a step function. Outside the range of the training inputs it keeps the value of the outermost leaf, however clear the trend. Unlike [[Linear Regression]], trees cannot extrapolate, and neither can the forests and boosted trees below.

## Deep trees overfit

Keep splitting and every leaf eventually contains a single example (or identical ones): zero training error. Such a tree has memorized the noise. It is also unstable: change a few training points and the root split can change, and with it everything below. In the language of [[Overfitting and Generalization]], deep trees have low bias and very high variance.

Three standard controls, each a hyperparameter chosen on validation data ([[Train, Validation and Test Sets]]):

- **Maximum depth**: a tree of depth $$D$$ has at most $$2^D$$ leaves.
- **Minimum leaf size**: refuse splits that leave fewer than, say, 5 examples in a child.
- **Cost-complexity pruning**: grow a large tree $$T_0$$, then choose the subtree $$T$$ that minimizes

$$
C_\alpha(T) = \sum_{m=1}^{\lvert T \rvert} n_m\, I(R_m) + \alpha \lvert T \rvert ,
$$

where $$\lvert T \rvert$$ is the number of leaves and $$n_m$$ the number of examples in leaf $$m$$. The first term is the error that remains, and the second charges a price $$\alpha$$ for every leaf.

For example, compare a tree with 10 leaves and a first term of 4 with a pruned one that has 3 leaves and a first term of 9. At $$\alpha = 0.5$$ their costs are $$4 + 5 = 9$$ and $$9 + 1.5 = 10.5$$, so the large tree wins. At $$\alpha = 1$$ they are $$4 + 10 = 14$$ and $$9 + 3 = 12$$, so the small one wins.

This is [[Regularization]] again: a training loss plus a penalty on size, with $$\alpha$$ trading the two. As $$\alpha$$ grows, the best subtree shrinks through a nested sequence of prunings, and cross-validation picks $$\alpha$$.

Growing deep and then pruning works better than stopping early, because a split that looks useless on its own can enable a very useful split below it (an XOR pattern is the classic case: neither feature alone separates the classes, both together do).

## Bagging and random forests

Since a single deep tree has low bias and high variance, average many of them. If we had $$B$$ independent training sets, averaging $$B$$ trees would keep the bias and divide the variance by $$B$$. We have only one training set, so **bagging** (bootstrap aggregating) fakes the others: draw $$B$$ **bootstrap samples**, each $$n$$ examples drawn with replacement from the $$n$$ training examples; grow a deep, unpruned tree on each; predict by averaging (regression) or voting (classification).

### Why correlation limits the gain

The bootstrapped trees are not independent: they are trained on overlapping data and tend to choose the same strong features at the top. Suppose each tree's prediction at a point has variance $$\sigma^2$$ and each pair of trees has correlation $$\rho$$. The variance of the average $$\bar f = \frac{1}{B} \sum_b f_b$$ is

$$
\operatorname{Var}[\bar f] = \frac{1}{B^2} \Big( \sum_b \operatorname{Var}[f_b] + \sum_{b \ne b'} \operatorname{Cov}[f_b, f_{b'}] \Big)
$$

$$
= \frac{1}{B^2} \big( B \sigma^2 + B(B - 1) \rho \sigma^2 \big)
$$

$$
= \rho\, \sigma^2 + \frac{1 - \rho}{B}\, \sigma^2 .
$$

The second term vanishes as $$B$$ grows; the first does not. With $$\rho = 0.6$$, even infinitely many trees only cut the variance to $$0.6\,\sigma^2$$; with $$\rho = 0.3$$, to $$0.3\,\sigma^2$$. Adding trees never hurts (it does not cause overfitting) but quickly stops helping. To go further, lower $$\rho$$.

**Random forests** lower it by injecting randomness into each split: at every node, only a random subset of $$m$$ of the $$d$$ features may be considered. Common defaults are $$m \approx \sqrt d$$ for classification and $$m \approx d/3$$ for regression. A dominant feature can then no longer sit at the top of every tree, so the trees differ more and their errors partly cancel. Each tree gets slightly worse, but the average gets better. Check the default in your library: scikit-learn's `RandomForestRegressor` considers all $$d$$ features, which is plain bagging, unless you set `max_features`.

Figure 2 puts a shallow tree, a fully grown tree and a forest side by side on real data: telling three penguin species apart from two bill measurements.

<figure class="nb-fig">
<img src="/assets/img/notebook/decision-trees-penguins.png" alt="Four panels on 342 Palmer penguins plotted by bill length (x) and bill depth (y), coloured by species: Adelie (orange), Chinstrap (pink), Gentoo (green). a: a depth-2 tree cuts the plane into four axis-aligned rectangles, three species regions, with training accuracy 0.94. b: a fully grown tree with 21 leaves carves thin vertical slivers and small notches around individual points, training accuracy 1.00. c: a random forest of 300 trees has a staircase-like boundary that follows the class borders more finely, training accuracy 1.00. d: accuracy against maximum tree depth from 1 to 12; training accuracy (blue) climbs to 1.00, held-out accuracy (red) levels off near 0.95 from depth 4 on, and a dashed line marks the forest's held-out accuracy of 0.96 above every single tree." loading="lazy">
<figcaption>Figure 2. Trees and a forest classifying 342 penguins by bill length and bill depth. (a) A depth-2 tree: four rectangles, already 94% right. (b) A fully grown tree: 100% on the training data, with thin slivers that exist only to catch one or two points. (c) A random forest of 300 trees: its boundary is the average of many staircases. (d) With depth, training accuracy keeps rising while held-out accuracy stalls at about 0.95; the forest reaches 0.958. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

### Out-of-bag error

A bootstrap sample misses each given example with probability $$(1 - 1/n)^n \approx e^{-1} \approx 0.368$$. So every example is left out of about a third of the trees, and those trees can predict it as if it were validation data. Averaging these **out-of-bag** predictions over all examples gives an estimate of test error at no extra cost, without a separate validation set.

## Boosting

Bagging grows big independent trees in parallel and averages them to cut variance. **Boosting** grows small trees *in sequence*, each one correcting the errors of the ensemble so far, to cut bias.

Start from a constant, $$F_0(x) = \bar y$$. At round $$m$$, fit a small regression tree $$h_m$$ (depth 1 to 6, say) to the current **residuals** $$r_i = y_i - F_{m-1}(x_i)$$, then add a damped copy of it:

$$
F_m(x) = F_{m-1}(x) + \nu\, h_m(x),
$$

with a **learning rate** (shrinkage) $$\nu$$ such as 0.1. Many small steps generalize better than a few big ones, at the cost of more rounds; the number of rounds is chosen by early stopping on validation data.

### A boosting step by hand

Four points $$x = 1, 2, 3, 4$$ with targets $$y = (1, 2, 6, 7)$$. Start with the mean, $$F_0 = 4$$; the MSE is $$(9 + 4 + 4 + 9)/4 = 6.5$$.

1. Residuals: $$r = (-3, -2, 2, 3)$$.
2. Fit a stump (a depth-1 tree) to the residuals. The best split is between $$x = 2$$ and $$x = 3$$, with leaf means $$-2.5$$ and $$2.5$$.
3. Update with $$\nu = 0.5$$: $$F_1 = 4 + 0.5 \times (-2.5, -2.5, 2.5, 2.5) = (2.75, 2.75, 5.25, 5.25)$$.
4. New residuals $$(-1.75, -0.75, 0.75, 1.75)$$, MSE $$= 1.81$$. The next stump will split these again.

### Gradient descent in function space

Why fit the residuals? Because they say which way to move each prediction to lower the loss. Take the first point above: the target is 1 and the prediction is 4. With squared loss $$L = \frac12 (y_i - F(x_i))^2$$, the derivative of the loss with respect to the prediction is $$4 - 1 = 3$$, so raising the prediction raises the loss. The negative of that derivative is $$-3$$, which is exactly the residual. In general:

$$
-\frac{\partial L}{\partial F(x_i)} = y_i - F(x_i) = r_i .
$$

[[Gradient Descent]], covered in a later chapter, lowers a loss by taking small steps along the negative gradient. Boosting does the same, with the $$n$$ predicted values in the place of the parameters. Each round has three parts:

1. Compute the negative gradient at every training point. This says how each prediction should move.
2. Fit a tree $$h_m$$ to these numbers. The tree is needed because the step must be a function defined everywhere, not just at the training points: $$h_m$$ is the best tree-shaped approximation of the negative gradient.
3. Add $$\nu$$ times the tree, a step of size $$\nu$$ in that direction.

**Gradient boosting** applies these steps to any differentiable loss. For the logistic loss the "residuals" become $$y_i - \hat p_i$$, label minus predicted probability, exactly the error signal of [[Logistic Regression]]. AdaBoost, the first successful boosting algorithm, turns out to be the same scheme with the exponential loss.

Modern libraries (XGBoost, LightGBM, CatBoost) add second-order (Newton) steps, an L2 penalty on the leaf values, row and feature subsampling, and fast histogram-based split finding. On tabular data with heterogeneous features (business records, clinical variables, sensor summaries), gradient-boosted trees remain among the strongest and most reliable methods, often matching or beating [[Neural Networks]], which win instead on images, audio and text, where the raw inputs are homogeneous and the structure is learned.

The strongest challenger is recent. **Tabular foundation models** such as [TabPFN](https://arxiv.org/abs/2207.01848) are transformers pretrained on synthetic tables. They read the whole training set as context and predict the test rows in one forward pass, with no fitting ([[In-Context Learning]]). On the 142 datasets of a 2026 benchmark, [BeyondArena](https://arxiv.org/abs/2606.30410), open models of this kind led on small tables and stayed competitive up to about 100,000 training rows. Tuned boosted trees and neural networks still won on larger tables, and on grouped data, where the test rows come from groups (customers, machines, sites) never seen in training. These rankings move fast: in December 2026 a newer model with open weights (for non-commercial use only), [Causilo 1.5](https://arxiv.org/abs/2612.08668), reported leading on the grouped data as well, but still not on tables with more than 100,000 training rows.

## Reading a forest

A forest of 500 trees is no longer readable. Two common summaries: **impurity-based importance** adds up, for each feature, the impurity decrease of every split that used it; it is free but biased toward features with many distinct values, which offer more candidate thresholds. **Permutation importance** shuffles one feature's column in the validation data and measures how much the score drops; it is slower and more honest, but it splits credit between correlated features, since the model can fall back on the copy.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A node holds 5 positive and 5 negative examples. A split sends (4+, 1−) left and (1+, 4−) right. Compute the Gini impurity decrease.</summary>

The parent has $$G = 0.5$$. Each child has proportions $$(0.8, 0.2)$$, so $$G = 1 - 0.64 - 0.04 = 0.32$$. Both children weigh $$5/10$$, so the weighted child impurity is 0.32 and $$\Delta_G = 0.5 - 0.32 = 0.18$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Each tree's prediction has variance $$\sigma^2$$ and any two trees have correlation $$\rho = 0.5$$. What is the variance of the average of 10 trees, and of infinitely many? What do random forests do about it?</summary>

$$\rho\sigma^2 + (1 - \rho)\sigma^2/B$$ gives $$0.5\sigma^2 + 0.05\sigma^2 = 0.55\,\sigma^2$$ for $$B = 10$$, and only $$0.5\,\sigma^2$$ in the limit. More trees cannot beat the correlation term, so random forests lower $$\rho$$ by letting each split consider only a random subset of the features (see [Why correlation limits the gain](#why-correlation-limits-the-gain)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Before training a decision tree, should you standardize the features or take the log of a skewed one?</summary>

It makes no difference. A split only asks whether $$x_j$$ is below a threshold, and any increasing transformation of a feature keeps the order of the values, so the same partitions and the same tree come out. Scaling matters for distance- and gradient-based models, not for trees.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Can adding more trees make a random forest overfit? What about adding more rounds to gradient boosting?</summary>

Adding trees to a forest never hurts; the average just stops improving. Boosting is different: each round fits the current residuals further, so with enough rounds it fits the noise, and the number of rounds must be chosen by early stopping on validation data.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In gradient boosting for binary classification with the logistic loss, what target does each new tree fit?</summary>

The negative gradient of the loss with respect to the current predictions, which for the logistic loss is $$y_i - \hat p_i$$, the label minus the predicted probability. For squared loss the same recipe gives the ordinary residuals (see [Gradient descent in function space](#gradient-descent-in-function-space)).

</details>

## Learn more

- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 8 "Tree-Based Methods" (trees, bagging, random forests, boosting).
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), ch. 10 "Boosting and Additive Trees" and ch. 15 "Random Forests".
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): the tree-based and ensemble methods section.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Trees and a forest classifying 342 penguins by bill length and bill depth.

(a) A depth-2 tree: four rectangles, already 94% right on the training data.

(b) Grown until every leaf is pure, the tree reaches 100% training accuracy with 21 leaves, several of them thin slivers that exist only to capture one or two points.

(c) A random forest of 300 bootstrapped trees (with two features, each split may consider only one, chosen at random): it also fits the training data perfectly, but its boundary is an average of many different staircases.

(d) Accuracy against maximum depth, estimated by 5-fold cross-validation repeated 10 times. Training accuracy keeps rising to 1.00 while held-out accuracy stalls at about 0.95 (0.947 at depth 6, 0.946 fully grown); the forest reaches 0.958, better than any single tree.

</div>
