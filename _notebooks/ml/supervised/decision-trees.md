---
title: Decision Trees and Ensembles
updated: 2027-01-02
order: 6
tags: [supervised]
aliases: [Decision Trees, Random Forests]
---

> **Why it matters.** A decision tree predicts by asking a few simple yes/no questions, so a person can read a small tree and check it. Its inputs may mix numbers and categories, and they need no scaling. A single tree is usually not very accurate, but many together are. Built one after another, each correcting the previous ones (gradient boosting), trees are among the most accurate models for tables of data with rows and columns. Built separately and averaged (random forests), they give a good first result with little tuning.

**Builds on:** [[Entropy]] · [[Overfitting and Generalization]] · [[Loss Functions]]<br>**Leads to:** [[Gradient Descent]] · [[Neural Networks]]
{: .nb-path}

## Twenty questions about the input

A doctor triaging a patient asks a few yes/no questions: "Is the temperature above 38 °C? If so, is the patient older than 65?" Each answer narrows the possibilities until a decision is obvious. A **decision tree** learns such a sequence of questions from data.

Each question is a **node** of the tree. It compares one feature $$x_j$$ of the input with a threshold $$s$$: "is $$x_j < s$$?", for example "is the age below 65?". The answer leads along a branch to the next node, or to an end point, a **leaf**. To predict for a new input, start at the top node, the **root**, and follow the answers down to a leaf. During training, every training example also ended up in some leaf. The prediction is what the examples in this leaf say:

- To predict a class (classification), take the class most of them have. The share of each class also estimates its probability: 9 sick patients out of 10 in the leaf give 0.9.
- To predict a number (regression), take the average of their known values.

With two features we can draw this. Each input is a point in a plane, and the question "is $$x_1 < 3$$?" cuts the plane with a vertical line, a question about $$x_2$$ with a horizontal one. Each further question cuts one of the pieces again. So the tree divides the plane into rectangles $$R_1, \dots, R_M$$, one per leaf, and gives the same answer everywhere inside a rectangle. As a formula:

$$
f(x) = \sum_{m=1}^{M} c_m \,[x \in R_m].
$$

Here $$M$$ is the number of leaves and $$c_m$$ is the prediction of leaf $$m$$. The bracket $$[x \in R_m]$$ is 1 if $$x$$ lies in rectangle $$R_m$$ and 0 otherwise. Since $$x$$ lies in exactly one rectangle, only that leaf's $$c_m$$ survives in the sum.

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
<figcaption>Figure 1. A depth-2 tree (left), which asks two questions on every path, and the rectangles it makes (right). The root's test x₁ &lt; 3 is the thick vertical line; each child then splits its own half at a different height of x₂. Four leaves, four rectangles, one constant prediction (orange or blue) in each. Every boundary is parallel to an axis.</figcaption>
</figure>

A question only asks whether $$x_j$$ is below $$s$$, so only the order of the values matters, not their size. That is why trees need no feature scaling. Measuring age in months instead of years, or taking the log of an income, keeps the order, and the tree finds the same groups of training examples. Categories work too, with questions such as "is the blood type A or B?".

Cuts parallel to the axes also have a cost. If the true border between two classes is diagonal, such as $$x_1 = x_2$$, no single cut follows it. The tree has to imitate it by a staircase of many small rectangles.

## Choosing a split

How does the computer choose the questions? Comparing all possible trees would take far too long, because their number explodes with the size of the data (the problem is NP-hard: no fast exact method is known). So trees are grown **greedily**, one question at a time. At each node, try every feature $$j$$ and every threshold $$s$$, and keep the question, called a **split**, that looks best right now. It is never changed later.

For a feature with numerical values, few thresholds need to be tried. If the sorted ages in a node are 30, 40 and 60, every threshold between 40 and 60 makes the same two groups, so the midpoint 50 is enough. With $$n$$ examples in the node there are at most $$n - 1$$ such midpoints.

A split is good if it separates the classes, so that each of the two new nodes, the **children**, contains mostly one class. A node with only one class is called **pure**. How mixed a node is, is measured by an **impurity**. Write $$p_1, \dots, p_K$$ for the shares of the $$K$$ classes in the node. Two measures are common:

- **Gini impurity**: $$G = \sum_k p_k (1 - p_k) = 1 - \sum_k p_k^2$$. Draw an example from the node at random, put it back, and draw again. $$G$$ is the probability that the two have different classes.
- **[[Entropy]]**: $$H = -\sum_k p_k \log_2 p_k$$, in bits. It is the average number of yes/no questions needed to find out the class of a random example.

Both are 0 for a pure node. They are largest when the classes are evenly mixed: for two classes with shares 0.5 and 0.5, $$G = 1 - 0.25 - 0.25 = 0.5$$ and $$H = 1$$ bit.

Now compare the node before the split, the **parent**, with its two children. Of its $$n$$ examples, $$n_L$$ go left and $$n_R$$ go right. Write $$I$$ for the chosen impurity, $$G$$ or $$H$$. The quality of the split is the **impurity decrease**: the impurity of the parent minus the average impurity of the children, where each child counts by its share of the examples:

$$
\Delta = I(\text{parent}) - \frac{n_L}{n}\, I(\text{left}) - \frac{n_R}{n}\, I(\text{right}).
$$

Because of the weights, splitting a single example off a node of 1,000 mixed ones gains almost nothing: the pure child counts for only $$1/1000$$. When $$I$$ is the entropy, $$\Delta$$ is called the **information gain**. It is the number of bits that the answer to the question tells you about the class (the [[Mutual Information|mutual information]] between the two).

### Information gain on eight examples

A node holds 8 examples, 4 positive and 4 negative, so $$G = 0.5$$ and $$H = 1$$ bit. Two candidate splits:

- **Split A** sends (3+, 1−) left and (1+, 3−) right, that is, 3 positives and 1 negative to the left, 1 positive and 3 negatives to the right.
- **Split B** sends (4+, 2−) left and (0+, 2−) right.

**Split A.** Each child has one class with share $$3/4 = 0.75$$ and the other with 0.25. Which class is the larger one makes no difference to the impurity:

$$
G = 1 - 0.75^2 - 0.25^2 = 0.375, \qquad H = -0.75 \log_2 0.75 - 0.25 \log_2 0.25 = 0.811 .
$$

Both children hold 4 of the 8 examples, and both have the same impurity, so their average is 0.375 for Gini and 0.811 for entropy. The Gini decrease is $$\Delta_G = 0.5 - 0.375 = 0.125$$, and the information gain is $$1 - 0.811 = 0.189$$ bits.

**Split B.** The left child holds 6 examples, 4 positive and 2 negative, so its shares are $$(2/3, 1/3)$$: $$G = 1 - 4/9 - 1/9 = 0.444$$ and $$H = 0.918$$ bits. The right child is pure: $$G = H = 0$$. With weights $$6/8$$ and $$2/8$$:

$$
\Delta_G = 0.5 - \tfrac{6}{8} \times 0.444 = 0.167, \qquad \text{gain} = 1 - \tfrac{6}{8} \times 0.918 = 0.311 \text{ bits}.
$$

Split B gives the larger decrease under both measures, so the tree asks question B. In practice Gini and entropy pick the same split in almost all cases. Many libraries use Gini by default because it needs no logarithm and is a little faster to compute.

### Why not just count mistakes?

A simpler impurity would be the **misclassification rate**: predict the most common class of the node and count the share of examples that do not have it, $$1 - \max_k p_k$$. On the example above it cannot tell the two splits apart. The parent gets 4 of 8 wrong. Split A gets 1 wrong in each child, 2 of 8 in total. Split B gets the 2 negatives in the left child wrong and none on the right, also 2 of 8. But Split B is the more useful one. Its right child is finished, and only the left one needs more questions, while Split A leaves two mixed children.

The misclassification rate can even show no progress at all. Take a node with 8 positives and 2 negatives, and a split that sends (4+, 0−) left and (4+, 2−) right. The left child is pure, which is real progress. But both children still predict positive, so the same 2 examples are wrong before and after. In the table, the right child has 2 wrong of 6, which is 0.333, and its Gini impurity is $$1 - (4/6)^2 - (2/6)^2 = 0.444$$. The parent's Gini impurity is $$1 - 0.8^2 - 0.2^2 = 0.32$$:

| Impurity | Parent | Left, weight 4/10 | Right, weight 6/10 | Decrease |
| --- | --- | --- | --- | --- |
| Misclassification | 0.2 | 0 | 0.333 | $$0.2 - 0.6 \times 0.333 = 0$$ |
| Gini | 0.32 | 0 | 0.444 | $$0.32 - 0.6 \times 0.444 = 0.053$$ |

The difference comes from the shape of each function when you plot it against the share of positives in a node. The parent's share, 0.8 here, is the weighted average of the children's shares, 1 and 0.667: $$0.4 \times 1 + 0.6 \times 0.667 = 0.8$$.

- The misclassification rate is a straight line on each side of 0.5. If both children are on the same side, averaging two points of a straight line gives a point on the same line, so the average impurity equals the parent's and the decrease is 0.
- Gini and entropy are curves that bend downward everywhere (*strictly concave*). Averaging two different points of such a curve always gives a point below the curve; this fact is called Jensen's inequality. So any split whose children have different shares lowers the average impurity. The decrease is largest when the shares in the children are pushed far apart, toward 0 and 1.

### Regression trees

When the target is a number, such as a price, a leaf predicts the mean $$\bar y$$ of the target values $$y_i$$ in it. The impurity is the sum of the squared distances to this mean, $$\sum_{i \in \text{node}} (y_i - \bar y)^2$$. A node with the values 1, 2, 6, 7 has mean 4 and impurity $$9 + 4 + 4 + 9 = 26$$. Splitting it into (1, 2) and (6, 7), with means 1.5 and 6.5, leaves only $$0.5 + 0.5 = 1$$. The tree chooses the split that leaves the smallest total. So it minimizes the [[Loss Functions|squared loss]], one split at a time.

Inside a leaf the prediction is constant, so the graph of a regression tree looks like a staircase. Beyond the largest training input it stays at the value of the last leaf, even if the data rise steadily up to that point. A tree trained on flats of up to 100 m² gives a flat of 200 m² the price of the largest ones it knows. A line from [[Linear Regression]] would continue the trend. Random forests and boosted trees, below, have the same limit, because they are built from such trees.

## Deep trees overfit

If we keep splitting, in the end every leaf contains a single example, or several with the same label. The tree then makes no errors on the training data. But it has also memorized the noise, such as wrong labels and chance measurements, and it makes errors on new data. This is overfitting. Such a tree is also unstable: change a few training points and the question at the root can change, and with it everything below. In the language of [[Overfitting and Generalization]], a deep tree has low **bias** (on average over many training sets it is close to the truth) but high **variance** (it changes a lot from one training set to the next).

Three settings limit the size of the tree. Their values are chosen by comparing results on validation data, examples not used for growing the tree ([[Train, Validation and Test Sets]]):

- **Maximum depth**: a tree of depth $$D$$ has at most $$2^D$$ leaves.
- **Minimum leaf size**: refuse splits that leave fewer than, say, 5 examples in a child.
- **Cost-complexity pruning**: grow a large tree first. Then cut off branches again (**pruning**), so that a node with its whole branch becomes a leaf. Among all trees $$T$$ that can be made this way, choose the one that minimizes

$$
C_\alpha(T) = \sum_{m=1}^{\lvert T \rvert} n_m\, I(R_m) + \alpha \lvert T \rvert ,
$$

where $$\lvert T \rvert$$ is the number of leaves, $$n_m$$ the number of training examples in leaf $$m$$, and $$I(R_m)$$ the impurity of that leaf. The first term is the impurity that remains in all leaves together. The second charges a price $$\alpha$$ (alpha), which we choose, for every leaf.

For example, compare a tree with 10 leaves and a first term of 4 with a pruned one that has 3 leaves and a first term of 9. At $$\alpha = 0.5$$ their costs are $$4 + 5 = 9$$ and $$9 + 1.5 = 10.5$$, so the large tree wins. At $$\alpha = 1$$ they are $$4 + 10 = 14$$ and $$9 + 3 = 12$$, so the small one wins.

This is the idea of [[Regularization]]: minimize the training loss plus a penalty on the size of the model. As $$\alpha$$ grows, more and more branches are cut. The best $$\alpha$$ is chosen by cross-validation, which measures the error on parts of the data held back in turn.

Why not simply stop growing early? Because a split that looks useless can make the next one very useful. Suppose a point is positive when exactly one of two switches is on (the XOR pattern). Asking about the first switch leaves both children half positive and half negative, so the impurity does not decrease at all. But one more question, about the second switch, then makes every leaf pure. A tree that stops at the first useless split never gets there.

## Bagging and random forests

A single deep tree is right on average but varies a lot. Averaging removes variation. If we had $$B$$ independent training sets and grew one tree on each, the average of the $$B$$ trees would have the same bias but only $$1/B$$ of the variance. We have only one training set, so **bagging** (short for bootstrap aggregating) imitates the others:

1. Make $$B$$ **bootstrap samples**. Each one is made by drawing $$n$$ examples at random from the $$n$$ training examples, putting each back after it is drawn. Some examples then appear twice or more, others not at all.
2. Grow a deep tree, without pruning, on each bootstrap sample.
3. To predict, take the average of all trees (regression) or the class most trees vote for (classification).

### Why correlation limits the gain

The bagged trees are not independent. They are grown on overlapping data and tend to choose the same strong features near the root, so they often make the same mistakes, and averaging does not remove a shared mistake. We can compute how much is lost. Write $$f_b$$ for the prediction of tree $$b$$ at some point. Suppose each $$f_b$$ has variance $$\sigma^2$$ and each pair of trees has correlation $$\rho$$ (rho): 0 means unrelated, 1 means that they always move together. The covariance of a pair is then $$\rho\sigma^2$$. The variance of a sum is the sum of all variances and all covariances of pairs, and there are $$B$$ trees and $$B(B-1)$$ ordered pairs. So the average $$\bar f = \frac{1}{B} \sum_b f_b$$ has the variance

$$
\operatorname{Var}[\bar f] = \frac{1}{B^2} \Big( \sum_b \operatorname{Var}[f_b] + \sum_{b \ne b'} \operatorname{Cov}[f_b, f_{b'}] \Big)
$$

$$
= \frac{1}{B^2} \big( B \sigma^2 + B(B - 1) \rho \sigma^2 \big)
$$

$$
= \rho\, \sigma^2 + \frac{1 - \rho}{B}\, \sigma^2 .
$$

The second term goes to 0 as $$B$$ grows, but the first does not. Take $$\rho = 0.6$$. With $$B = 100$$ trees the variance is $$0.6\,\sigma^2 + 0.004\,\sigma^2$$, and infinitely many trees only bring it to $$0.6\,\sigma^2$$. With $$\rho = 0.3$$ the limit is $$0.3\,\sigma^2$$. So adding trees does not cause overfitting, but after the first hundred or so it changes little. To get a lower variance, $$\rho$$ must be lower: the trees must differ more from each other.

**Random forests** make them differ by adding chance to every split. At each node, only $$m$$ of the $$d$$ features, drawn at random, may be used for the question. Common choices are $$m \approx \sqrt d$$ for classification and $$m \approx d/3$$ for regression; with $$d = 100$$ features that is 10 and 33. Without this rule, the strongest feature would be at the root of almost every tree. Now it is often not available, and other features get their turn. Each single tree gets slightly worse, but the trees share fewer mistakes, and the average usually gets better. Check the default in your library: scikit-learn's `RandomForestRegressor` allows all $$d$$ features at every split, which is plain bagging, unless you set `max_features`.

Figure 2 puts a shallow tree, a fully grown tree and a forest side by side on real data: telling three penguin species apart from two bill measurements.

<figure class="nb-fig">
<img src="/assets/img/notebook/decision-trees-penguins.png" alt="Four panels on 342 Palmer penguins plotted by bill length (x) and bill depth (y), coloured by species: Adelie (orange), Chinstrap (pink), Gentoo (green). a: a depth-2 tree cuts the plane into four axis-aligned rectangles, three species regions, with training accuracy 0.94. b: a fully grown tree with 21 leaves carves thin vertical slivers and small notches around individual points, training accuracy 1.00. c: a random forest of 300 trees has a staircase-like boundary that follows the class borders more finely, training accuracy 1.00. d: accuracy against maximum tree depth from 1 to 12; training accuracy (blue) climbs to 1.00, held-out accuracy (red) levels off near 0.95 from depth 4 on, and a dashed line marks the forest's held-out accuracy of 0.96 above every single tree." loading="lazy">
<figcaption>Figure 2. Trees and a forest classifying 342 penguins by bill length and bill depth. (a) A depth-2 tree: four rectangles, already 94% right. (b) A fully grown tree: 100% on the training data, with thin slivers that exist only to catch one or two points. (c) A random forest of 300 trees: its boundary is the average of many staircases. (d) Accuracy is the share of penguins classified correctly. With more depth it keeps rising on the training data, but on penguins not used for training it stalls at about 0.95; the forest reaches 0.958 there. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

### Out-of-bag error

Bagging also gives a free test. In one random draw, a given example is missed with probability $$1 - 1/n$$. A bootstrap sample makes $$n$$ independent draws, so it misses the example every time with probability $$(1 - 1/n)^n$$. For large $$n$$ this is close to $$e^{-1} \approx 0.368$$. So each example is absent from the samples of more than a third of the trees. These trees have never seen it, and their vote on it is a fair test. This is called its **out-of-bag** prediction. The error rate of these predictions over all examples estimates the error on new data, without setting aside a separate validation set.

## Boosting

Bagging grows large trees separately and averages them, which lowers the variance. **Boosting** grows small trees *one after another*. A small tree alone is too simple (high bias), but each new one corrects the errors that the sum of the earlier ones still makes, so the bias falls step by step.

Start with the same prediction for every input, the average target: $$F_0(x) = \bar y$$. Here $$F_m$$ is the whole model after $$m$$ rounds. In round $$m$$, compute for each training example what is still missing, the **residual** $$r_i = y_i - F_{m-1}(x_i)$$. Train a small regression tree $$h_m$$, with a depth of 1 to 6, to predict these residuals. Then add a reduced copy of it to the model:

$$
F_m(x) = F_{m-1}(x) + \nu\, h_m(x).
$$

The factor $$\nu$$ (nu), for example 0.1, is called the **learning rate**. With a small $$\nu$$ each tree corrects only a part of the error, so no single tree has much influence. This usually gives a lower error on new data than adding full trees, but it needs more rounds. With too many rounds the model starts to fit the noise. So measure the error on validation data after every round, and stop when it no longer falls (**early stopping**).

### A boosting step by hand

Take four training points with inputs $$x = 1, 2, 3, 4$$ and targets $$y = (1, 2, 6, 7)$$. Start with the average target for all four, $$F_0 = (1 + 2 + 6 + 7)/4 = 4$$.

1. The residuals, target minus 4, are $$r = (-3, -2, 2, 3)$$. Their squares give a mean squared error (MSE) of $$(9 + 4 + 4 + 9)/4 = 6.5$$.
2. Fit a **stump**, a tree with a single question, to the residuals. The best split is between $$x = 2$$ and $$x = 3$$, because it separates the negative residuals from the positive ones. The leaves predict the means $$(-3 - 2)/2 = -2.5$$ and $$(2 + 3)/2 = 2.5$$.
3. Add half of the stump ($$\nu = 0.5$$). The predictions for the four points become $$F_1 = 4 + 0.5 \times (-2.5, -2.5, 2.5, 2.5) = (2.75, 2.75, 5.25, 5.25)$$.
4. The new residuals are $$(1 - 2.75,\ 2 - 2.75,\ 6 - 5.25,\ 7 - 5.25) = (-1.75, -0.75, 0.75, 1.75)$$, and the MSE has fallen from 6.5 to 1.81. The next stump is fitted to these new residuals.

### Gradient descent in function space

Why fit the residuals? Because they say which way to move each prediction to lower the loss. Take the first point above: the target is 1 and the prediction is 4. With squared loss $$L = \frac12 (y_i - F(x_i))^2$$, the derivative of the loss with respect to the prediction is $$4 - 1 = 3$$, so raising the prediction raises the loss. The negative of that derivative is $$-3$$: move the prediction down. This is exactly the residual $$1 - 4$$. In general:

$$
-\frac{\partial L}{\partial F(x_i)} = y_i - F(x_i) = r_i .
$$

[[Gradient Descent]], covered in a later chapter, lowers a loss by taking small steps along the negative gradient. Boosting does the same, with the $$n$$ predicted values in the place of the parameters. Each round has three parts:

1. Compute the negative gradient at every training point. This says how each prediction should move.
2. Fit a tree $$h_m$$ to these numbers. The tree is needed because the step must be a function defined everywhere, not just at the training points: $$h_m$$ is the best tree-shaped approximation of the negative gradient.
3. Add $$\nu$$ times the tree, a step of size $$\nu$$ in that direction.

**Gradient boosting** applies these steps to any loss that has a derivative. To predict yes or no, the model outputs a score, which the sigmoid turns into a probability $$\hat p_i$$, and the loss is the logistic loss (cross-entropy). The numbers to fit then become $$y_i - \hat p_i$$, label minus predicted probability, the same error that drives [[Logistic Regression]]. AdaBoost, the first widely successful boosting algorithm, turns out to be the same procedure with another loss, the exponential loss $$e^{-y F(x)}$$ with labels ±1.

Widely used libraries are XGBoost, LightGBM and CatBoost. They improve the basic procedure in several ways:

- They use the second derivative of the loss too, to choose better leaf values (as in Newton's method).
- They add a penalty on large leaf values, so that a leaf with few examples cannot change the prediction much.
- They grow each tree on a random part of the rows and features, as in a random forest.
- They sort the values of a feature into a few hundred bins and try only the borders between bins as thresholds, which saves time.

In many tables each column has its own meaning and unit, such as age, postcode and last purchase. On such data gradient-boosted trees are among the most accurate methods, often as good as [[Neural Networks]] or better. Neural networks win on images, audio and text. There all inputs are of one kind (pixels, sound samples, words), and the useful features must be learned from combinations of many of them.

A newer kind of model now competes with boosted trees on tables. **Tabular foundation models** such as [TabPFN](https://arxiv.org/abs/2207.01848) are neural networks (transformers) trained in advance on a large number of artificially generated tables. For a new table they take all the training rows as input, together with the rows to predict, and output the predictions directly. No training on the new table is needed ([[In-Context Learning]]). [BeyondArena](https://arxiv.org/abs/2606.30410), a benchmark from 2026, compares methods on 142 datasets. Models of this kind with freely available weights led on small tables and stayed competitive up to about 100,000 training rows. Tuned boosted trees and neural networks still won on larger tables, and on grouped data, where the test rows come from groups (customers, machines, sites) never seen in training. These rankings move fast: in December 2026 a newer model with open weights (for non-commercial use only), [Causilo 1.5](https://arxiv.org/abs/2612.08668), reported leading on the grouped data as well, but still not on tables with more than 100,000 training rows.

## Reading a forest

Nobody can read a forest of 500 trees. Two common numbers summarize which features matter to it:

- **Impurity-based importance** adds up, for each feature, the impurity decrease of every split that used it. It costs nothing extra, because these decreases were computed during training. But it favours features with many different values. They offer many thresholds to try, and by chance one of them often looks good on the training data.
- **Permutation importance** works on validation data. Shuffle the values of one feature among the rows, so that they no longer belong to the right example, and measure how much the accuracy drops. This takes longer, but it measures the effect on data not used for training. It has a weakness too: if two features carry nearly the same information, shuffling one changes little because the model still has the other, and both look unimportant.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A node holds 5 positive and 5 negative examples. A split sends (4+, 1−) left and (1+, 4−) right. Compute the Gini impurity decrease.</summary>

The parent has shares $$(0.5, 0.5)$$, so $$G = 1 - 0.25 - 0.25 = 0.5$$. Each child holds 5 examples, 4 of one class and 1 of the other, so its shares are $$(0.8, 0.2)$$ and $$G = 1 - 0.64 - 0.04 = 0.32$$. Both children have the same size and the same impurity, so their average is 0.32, and the decrease is $$\Delta_G = 0.5 - 0.32 = 0.18$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Each tree's prediction has variance $$\sigma^2$$ and any two trees have correlation $$\rho = 0.5$$. What is the variance of the average of 10 trees, and of infinitely many? What do random forests do about it?</summary>

The variance of the average of $$B$$ trees is $$\rho\sigma^2 + (1 - \rho)\sigma^2/B$$. For $$B = 10$$ this is $$0.5\sigma^2 + 0.5\sigma^2/10 = 0.55\,\sigma^2$$. With infinitely many trees the second term disappears and $$0.5\,\sigma^2$$ remains. More trees cannot lower the first term, so random forests lower $$\rho$$ by letting each split consider only a random subset of the features (see [Why correlation limits the gain](#why-correlation-limits-the-gain)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Before training a decision tree, should you standardize the features or take the log of a skewed one?</summary>

It makes no difference. A split only asks whether $$x_j$$ is below a threshold, and standardizing or taking a log keeps the order of the values. So the tree can make exactly the same groups of training examples as before, and it chooses the same splits. Scaling does matter for models that compute distances, such as [[k-Nearest Neighbors]], or that are trained by gradient steps.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Can adding more trees make a random forest overfit? What about adding more rounds to gradient boosting?</summary>

Adding trees to a forest does not make it overfit. The trees are grown independently of each other, so more of them only make the average more stable, and after a while it stops changing. Boosting is different. Each new tree is trained on the errors that remain, and after enough rounds what remains is mostly noise, which the next trees then learn. So measure the error on validation data after each round and stop when it no longer falls.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In gradient boosting for binary classification with the logistic loss, what target does each new tree fit?</summary>

For each training example, the label minus the predicted probability, $$y_i - \hat p_i$$. If the label is 1 and the model says 0.3, the new tree is asked to output 0.7 there. This is the negative derivative of the logistic loss with respect to the model's score, which says how the score should move to lower the loss. For squared loss the same rule gives the ordinary residuals (see [Gradient descent in function space](#gradient-descent-in-function-space)).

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

(d) Accuracy against maximum depth, estimated by 5-fold cross-validation (split the data into 5 parts and predict each with a model trained on the other four), repeated 10 times with different random splits. Training accuracy keeps rising to 1.00 while held-out accuracy stalls at about 0.95 (0.947 at depth 6, 0.946 fully grown); the forest reaches 0.958, better than any single tree.

</div>
