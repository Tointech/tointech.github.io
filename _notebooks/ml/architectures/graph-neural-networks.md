---
title: Graph Neural Networks
updated: 2027-01-02
order: 9
tags: [architectures, graphs]
aliases: [GNN, Graph Convolutional Network, GCN, Message Passing]
---

> **Why it matters.** Much of the world's data is a set of things and the relations between them: people and friendships, atoms and bonds, papers and citations, users and the items they bought, roads and junctions. An MLP expects a list of fixed length in a fixed order, and a CNN expects a grid of pixels. Data like this has neither. A graph neural network (GNN) works on it directly: every node, meaning every thing in the graph, repeatedly collects vectors from the nodes it is linked to and uses them to update its own vector. Self-attention is the same idea on a graph in which every token is linked to every other.

**Builds on:** [[Neural Networks]] · [[Matrices]] · [[Convolutional Neural Networks]] · [[Attention]] · [[Embeddings]]<br>**Leads to:** [[Transformer]] · [[Semi-Supervised Learning]] · [[Contrastive Learning]]
{: .nb-path}

## Graphs as data

A **graph** $$G = (V, E)$$ is a set of $$n$$ **nodes** $$V$$ and a set of **edges** $$E$$, each edge linking two nodes. In machine learning every node $$i$$ also carries a **feature vector** $$x_i \in \mathbb{R}^d$$: the words of a paper, the element and charge of an atom, the age and interests of a user. Stacking them as rows gives the feature matrix $$X \in \mathbb{R}^{n \times d}$$. Edges may carry features too (bond type, distance, the date of a citation), and they may be directed (A follows B) or undirected (A and B are friends).

The structure is stored in the **adjacency matrix** $$A \in \{0, 1\}^{n \times n}$$, with $$A_{ij} = 1$$ if there is an edge between $$i$$ and $$j$$ ([[Matrices]]). For an undirected graph $$A$$ is symmetric. The **degree** $$d_i = \sum_j A_{ij}$$ counts the neighbours of $$i$$, the nodes it is linked to, and $$N(i)$$ denotes the set of those neighbours. (The $$d$$ without an index above is something else, the number of features.) The example used throughout this note has four nodes, with node 2 linked to the other three:

$$
A = \begin{pmatrix} 0 & 1 & 0 & 0 \\ 1 & 0 & 1 & 1 \\ 0 & 1 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{pmatrix}, \qquad d = (1, 3, 1, 1) .
$$

Row 2 is $$(1, 0, 1, 1)$$, because node 2 is linked to nodes 1, 3 and 4 but not to itself. Its sum is the degree $$d_2 = 3$$.

Real graphs are **sparse**: almost all possible edges are missing. In a social network with a billion users, a user has perhaps a few hundred friends, so nearly every entry of $$A$$ is 0. Programs therefore store only a list of the edges that exist, here 1–2, 2–3 and 2–4. The full $$n \times n$$ matrix is used to write down the formulas.

## Why an MLP or a CNN does not fit

Three things make graphs awkward for the networks seen so far.

**No canonical order.** The numbering of the nodes is arbitrary. If we swap the numbers of nodes 1 and 2 in the example, rows 1 and 2 of $$X$$ are swapped, and so are rows 1 and 2 and columns 1 and 2 of $$A$$, but the graph is the same. In general a renumbering is written with a permutation matrix $$P$$, which has a single 1 in every row and column. $$PX$$ reorders the rows, and $$PAP^\top$$ reorders the rows and columns. An MLP that gets all entries of $$A$$ as one long input vector would in general give different answers for the different numberings of the same graph, and $$n$$ nodes can be numbered in $$n!$$ ways (24 for four nodes). What we want instead is:

- for a per-node output $$H = f(X, A)$$, **permutation equivariance**: $$f(PX, PAP^\top) = P f(X, A)$$. Renumber the input and the outputs are renumbered the same way, nothing else changes;
- for one output per graph, **permutation invariance**: $$g(PX, PAP^\top) = g(X, A)$$. Renumbering does not change the output at all.

**Varying size and degree.** One graph has 30 nodes, the next 3,000, and within a graph one node has 2 neighbours and another 500. A fixed-size input layer cannot take that.

**No fixed neighbourhood shape.** A [[Convolutional Neural Networks|convolution]] works because every pixel has the same neighbourhood (one neighbour above, one to the left, and so on), each position with its own kernel weight. A node's neighbours have no "above" or "left"; they form an unordered set of varying size. So a GNN treats all neighbours alike, or weighs them by something computed from their features.

One design solves all three problems. Process every node with the same small network, and combine information from neighbours with a function that ignores their order, such as a sum, a mean or a maximum. Neither step depends on the numbering, and both work for any size and degree.

## Message passing

A **message-passing layer** computes a new vector $$h_i'$$ for every node from its current vector $$h_i$$ and those of its neighbours (Gilmer et al., 2017). In the first layer $$h_i$$ is the feature vector $$x_i$$. The layer has two steps:

$$
m_i = \bigoplus_{j \in N(i)} \phi\big(h_i, h_j, e_{ij}\big), \qquad h_i' = \psi\big(h_i, m_i\big) .
$$

1. **Aggregate.** Every neighbour $$j$$ sends a message $$\phi(h_i, h_j, e_{ij})$$, a vector computed from the vectors of both nodes and, if there are any, the features $$e_{ij}$$ of the edge. In the simplest case the message is just $$h_j$$. The sign $$\bigoplus$$ stands for a way of combining the messages that ignores their order: sum, mean or maximum. The result is $$m_i$$.
2. **Update.** The node combines its own vector with the aggregated message, $$h_i' = \psi(h_i, m_i)$$, where $$\psi$$ is a small neural network.

The functions $$\phi$$ and $$\psi$$ are shared by all nodes, as a convolution kernel is shared by all pixels, so the number of parameters does not depend on the size of the graph. The layer is permutation equivariant: renumbering the nodes only renumbers the $$h_i'$$.

Stacking layers widens what each node sees. After one layer $$h_i$$ depends on its neighbours; after two, on neighbours of neighbours; after $$L$$ layers, on every node that can be reached over at most $$L$$ edges ("within $$L$$ hops"). In the example, node 1 hears from node 3 only after two layers, through node 2. In a CNN the receptive field, the part of the image that one output depends on, grows with depth in the same way. The output vectors $$h_i$$ are **node [[Embeddings]]**: learned vectors that summarize a node together with its surroundings.

<figure class="nb-fig">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="Three panels. Left: a graph of four nodes, node 2 linked to nodes 1, 3 and 4, with feature vectors x1 = (1, 0), x2 = (0, 1), x3 = (1, 1), x4 = (2, 0). Middle: node 2 receives arrows from nodes 1, 3 and 4 weighted 0.35 each and a self-loop weighted 0.25; degrees with self-loops are 2 for the leaves and 4 for node 2. Right: the aggregate step gives m2 = (1.41, 0.60), and the update step ReLU(m2 W) with W = (1, -1) gives 0.81.">
<defs><marker id="gnn-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" orient="auto"><path class="t" d="M0,0 L10,5 L0,10 Z"/></marker></defs>
<text class="t tc" x="130" y="18">a. graph and features</text>
<line class="ax" x1="70" y1="62" x2="135" y2="135"/>
<line class="ax" x1="135" y1="135" x2="70" y2="208"/>
<line class="ax" x1="135" y1="135" x2="205" y2="190"/>
<circle class="c1 fb" cx="70" cy="62" r="16"/><text class="t tc" x="70" y="67">1</text>
<circle class="c2 thick fb" cx="135" cy="135" r="16"/><text class="t tc" x="135" y="140">2</text>
<circle class="c1 fb" cx="70" cy="208" r="16"/><text class="t tc" x="70" y="213">3</text>
<circle class="c1 fb" cx="205" cy="190" r="16"/><text class="t tc" x="205" y="195">4</text>
<text class="ts" x="92" y="58">x₁ = (1, 0)</text>
<text class="ts" x="157" y="128">x₂ = (0, 1)</text>
<text class="ts" x="92" y="226">x₃ = (1, 1)</text>
<text class="ts tc" x="205" y="225">x₄ = (2, 0)</text>
<text class="t tc" x="360" y="18">b. messages into node 2</text>
<line class="ax" x1="291.3" y1="75.5" x2="334.6" y2="119.3" marker-end="url(#gnn-arrow)"/>
<line class="ax" x1="291.3" y1="194.5" x2="334.6" y2="150.7" marker-end="url(#gnn-arrow)"/>
<line class="ax" x1="428.6" y1="180.5" x2="369.0" y2="146.0" marker-end="url(#gnn-arrow)"/>
<path class="ax" d="M341,120 C318,78 382,78 359,120" marker-end="url(#gnn-arrow)"/>
<circle class="c1 fb" cx="278" cy="62" r="16"/><text class="t tc" x="278" y="67">1</text>
<circle class="c1 fb" cx="278" cy="208" r="16"/><text class="t tc" x="278" y="213">3</text>
<circle class="c1 fb" cx="445" cy="190" r="16"/><text class="t tc" x="445" y="195">4</text>
<circle class="c2 thick fb" cx="350" cy="135" r="16"/><text class="t tc" x="350" y="140">2</text>
<text class="ts" x="322" y="94">0.35</text>
<text class="ts" x="320" y="190">0.35</text>
<text class="ts" x="402" y="156">0.35</text>
<text class="ts tc" x="350" y="76">0.25</text>
<text class="ts tc" x="278" y="36">d̃₁ = 2</text>
<text class="ts tc" x="278" y="244">d̃₃ = 2</text>
<text class="ts tc" x="445" y="224">d̃₄ = 2</text>
<text class="ts tc" x="350" y="170">d̃₂ = 4</text>
<text class="t tc" x="548" y="18">c. aggregate, update</text>
<rect class="cm" x="472" y="44" width="152" height="66" rx="4"/>
<text class="t tc" x="548" y="64">aggregate</text>
<text class="ts tc" x="548" y="83">m₂ = Σⱼ â₂ⱼ xⱼ</text>
<text class="ts tc" x="548" y="100">= (1.41, 0.60)</text>
<line class="ax" x1="548" y1="112" x2="548" y2="132" marker-end="url(#gnn-arrow)"/>
<rect class="cm" x="472" y="136" width="152" height="84" rx="4"/>
<text class="t tc" x="548" y="156">update</text>
<text class="ts tc" x="548" y="175">h₂′ = ReLU(m₂ W)</text>
<text class="ts tc" x="548" y="192">W = (1, −1)ᵀ</text>
<text class="ts tc" x="548" y="209">h₂′ = ReLU(0.81) = 0.81</text>
</svg>
<figcaption>Figure 1. One layer of the GCN, the network of the next section, on the example graph. (a) Four nodes with two features each. Nodes 1, 3 and 4 have only one neighbour; such nodes are called leaves. (b) Node 2 collects its neighbours' vectors and its own (the self-loop). Each message is scaled by 1/√(d̃₂ d̃ⱼ), where d̃ counts neighbours plus the node itself: 1/√8 ≈ 0.35 from each leaf and 1/4 from itself. (c) The weighted sum is passed through a shared weight matrix W and a ReLU. Every other node does the same at the same time, with the same W.</figcaption>
</figure>

## Graph Convolutional Networks

The **graph convolutional network** (GCN) of Kipf and Welling (2017) is the simplest widely used choice of $$\phi$$ and $$\psi$$. Each node adds up its own vector and its neighbours' vectors, each scaled by a number, then multiplies the sum by a learned weight matrix and applies a nonlinearity $$\sigma$$ such as ReLU:

$$
h_i' = \sigma\Big( \sum_{j \in N(i) \cup \{i\}} \frac{1}{\sqrt{\tilde d_i \, \tilde d_j}} \; W^\top h_j \Big) .
$$

Here $$\tilde d_i = d_i + 1$$ counts the neighbours of $$i$$ plus the node itself. The parts of the formula are:

- **The weight matrix $$W$$** is an ordinary linear layer, the same for every node.
- **The node itself is in the sum** (a *self-loop*). Without it, $$h_i'$$ would depend only on the neighbours.
- **The scaling** keeps the sum from growing in proportion to the degree. Without it, a node with 500 neighbours would add up 501 vectors and a node with 2 neighbours only 3, so its vector would be far longer. With every further layer this difference would grow again.
- **The scaling also uses the sender's degree $$\tilde d_j$$**, so a message from a hub (a node with many links) counts for less. To a node with $$\tilde d_i = 2$$, a neighbour with $$\tilde d_j = 2$$ sends with weight $$1/\sqrt{4} = 0.5$$, and a hub with $$\tilde d_j = 500$$ with weight $$1/\sqrt{1000} \approx 0.03$$. The hub is linked to very many nodes, so a link to it says little about the node at the other end.

**In matrix form**, one layer updates all nodes at once:

$$
H^{(l+1)} = \sigma\big(\hat A \, H^{(l)} \, W^{(l)}\big), \qquad \hat A = \tilde D^{-1/2} \tilde A \tilde D^{-1/2}, \qquad \tilde A = A + I ,
$$

where row $$i$$ of $$H^{(l)}$$ is the vector $$h_i$$ of node $$i$$ after $$l$$ layers, $$H^{(0)} = X$$, and $$W^{(l)}$$ is the weight matrix that takes layer $$l$$ to the next. Adding $$I$$ to $$A$$ puts in the self-loops. $$\tilde D$$ is the diagonal matrix of the degrees $$\tilde d_i$$, $$\tilde D^{-1/2}$$ has the entries $$1/\sqrt{\tilde d_i}$$ on its diagonal, and multiplying by it on both sides divides entry $$(i, j)$$ by $$\sqrt{\tilde d_i \tilde d_j}$$. Multiplying by $$\hat A$$ then mixes each node's row with its neighbours' rows, as one sparse matrix product.

The alternative **random-walk normalization** $$\tilde D^{-1} \tilde A$$ divides each row by its degree, so every node takes the plain mean of itself and its neighbours. In the GCN's own form the rows do not sum to exactly 1, but $$\hat A$$ is a symmetric matrix, and all its eigenvalues lie between −1 and 1 ([[Eigenvalues and Eigenvectors]]). So multiplying by it many times cannot make the vectors grow without limit.

The name "convolution" comes from how the paper derived the layer. An ordinary convolution can also be computed with the Fourier transform, which writes a signal as a sum of waves and multiplies each wave by a number. On a graph, the eigenvectors of the **graph Laplacian** $$L = I - D^{-1/2} A D^{-1/2}$$ take the place of the waves. Here $$D$$ is the diagonal matrix of the degrees $$d_i$$. The GCN layer is a simple approximation of such a convolution that uses $$L$$ only to the first power, with the self-loops added in the way shown above.

The cost of a layer grows only linearly with the size of the graph. Let $$\lvert E \rvert$$ be the number of edges, $$d$$ the number of features per node before the layer and $$d'$$ after it. The sparse product with $$\hat A$$ adds one vector of $$d$$ numbers per entry, which is $$O(\lvert E \rvert \, d)$$ work, and the product with $$W$$ takes $$O(n\, d\, d')$$.

### One GCN layer by hand

Take the graph of Figure 1. With self-loops the degrees are $$\tilde d = (2, 4, 2, 2)$$, so the entries of $$\hat A$$ are $$1/\sqrt{2 \cdot 2} = 1/2$$ on the leaves' diagonal, $$1/\sqrt{4 \cdot 4} = 1/4$$ for node 2 with itself, and $$1/\sqrt{2 \cdot 4} = 1/\sqrt 8 \approx 0.354$$ on every edge:

$$
\hat A = \begin{pmatrix} 1/2 & 1/\sqrt8 & 0 & 0 \\ 1/\sqrt8 & 1/4 & 1/\sqrt8 & 1/\sqrt8 \\ 0 & 1/\sqrt8 & 1/2 & 0 \\ 0 & 1/\sqrt8 & 0 & 1/2 \end{pmatrix}, \qquad X = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ 2 & 0 \end{pmatrix} .
$$

**Aggregate.** Row 2 of $$\hat A X$$ is the sum of the four feature vectors, weighted with row 2 of $$\hat A$$: $$\tfrac{1}{\sqrt8}(1, 0) + \tfrac14 (0, 1) + \tfrac{1}{\sqrt8}(1, 1) + \tfrac{1}{\sqrt8}(2, 0) = \big(\tfrac{4}{\sqrt8},\ \tfrac14 + \tfrac{1}{\sqrt8}\big) = (1.414,\ 0.604)$$. Node 1 gets $$\tfrac12 (1, 0) + \tfrac{1}{\sqrt8}(0, 1) = (0.5,\ 0.354)$$; likewise node 3 gets $$(0.5,\ 0.854)$$ and node 4 gets $$(1.0,\ 0.354)$$.

**Update.** Training would find $$W$$; here we choose $$W = (1, -1)^\top$$, which subtracts the second number from the first. For node 2 that is $$1.414 - 0.604 = 0.811$$ (computed before rounding). All four nodes give $$\hat A X W = (0.146,\ 0.811,\ -0.354,\ 0.646)$$. The ReLU sets the negative value to 0 and gives $$H^{(1)} = (0.146,\ 0.811,\ 0,\ 0.646)$$.

Two details of the result are worth a look. The sum for node 2, the hub of this graph, is $$(1.414, 0.604)$$. That is larger than the plain mean of the four vectors, $$\tfrac14 (1 + 0 + 1 + 2,\ 0 + 1 + 1 + 0) = (1.0, 0.5)$$, because row 2 of $$\hat A$$ sums to $$\tfrac14 + 3/\sqrt8 = 1.31$$, not 1. And node 1 weighs its own features at 0.5 but the hub's at only 0.354: messages from well-connected nodes are discounted.

### GCN in practice

Kipf and Welling used the GCN to classify nodes when only a few of them have labels, which is called **semi-supervised** learning ([[Semi-Supervised Learning]]). One of their datasets is Cora, a graph of 2,708 machine learning papers with 5,429 citation links. Each paper has one of 7 topics, and its features say which words of a fixed list occur in it. Only 20 papers per topic, 140 in all, are labelled. A two-layer GCN, $$\mathrm{softmax}\big(\hat A \,\mathrm{ReLU}(\hat A X W^{(0)})\, W^{(1)}\big)$$ with 16 hidden units, is trained with cross-entropy on the 140 labelled nodes only. It then classifies 81.5% of 1,000 test papers correctly, although guessing among 7 topics would be right only about one time in seven. The unlabelled papers help too. Their features enter the vectors of the labelled papers through $$\hat A$$, so the training of $$W$$ uses them. And since papers that cite each other get similar vectors, they also tend to get the same predicted topic. Figure 2 shows the model and the vectors of its hidden layer.

<figure class="nb-fig">
<img src="/assets/img/notebook/graph-neural-networks-gcn.png" alt="Two panels. a: a graph of four nodes X1 to X4 in an input layer with C channels, connected through hidden layers to the same graph in an output layer with F feature maps, nodes Z1 to Z4; Z1 and Z4 are linked by dashed arrows to labels Y1 and Y4. b: a scatter plot of a few thousand points in seven colours forming mostly separate clusters." width="680" loading="lazy">
<figcaption>Figure 2. (a) A multi-layer GCN for semi-supervised learning: every layer keeps the same graph (black edges) and transforms the C input channels of every node into F output channels; the loss uses the labels Y of only a few nodes. (b) The hidden-layer vectors of a two-layer GCN trained on Cora with 5% of the labels. The method t-SNE ([[PCA]] is a simpler one) places them in the plane so that similar vectors lie close together. Each point is a paper, coloured by topic: papers on the same topic end up close together.
<span class="nb-credit">Source: Kipf and Welling, <a href="https://arxiv.org/abs/1609.02907">Semi-Supervised Classification with Graph Convolutional Networks</a>, ICLR 2017, Fig. 1.</span></figcaption>
</figure>

Collecting vectors from the neighbours is useful even without any training. Figure 3, further below, shows this on Zachary's karate club, a well-known small social network: 34 members and their friendships, recorded before the club split into two factions after a conflict. The features are one-hot vectors, a 1 at the member's own number and 0 elsewhere, so they say nothing about the factions. The weights of the three-layer GCN are *random*. Still, its two outputs per member place the two later factions mostly on opposite sides (Figure 3b). This information can only come from the friendship graph.

## GraphSAGE

GCN, as first used, trains on one fixed graph with all its nodes present, and the full product with $$\hat A$$ touches every node at every step. This is a problem when the graph is too large for the memory, and when nodes appear after training (a new user, a new paper). **GraphSAGE** (Hamilton, Ying and Leskovec, 2017) handles both cases:

$$
h_i' = \sigma\Big( W \big[\, h_i \;\Vert\; \mathrm{AGG}\{h_j : j \in S(i)\} \,\big] \Big) .
$$

- The node's own vector and the aggregate of its neighbours are **concatenated** ($$\Vert$$), which means written one after the other as one longer vector, for example $$(1, 0) \,\Vert\, (2, 3) = (1, 0, 2, 3)$$. They are not summed, so $$W$$ can have different weights for the node itself and for its neighbours.
- $$\mathrm{AGG}$$ is the function that combines the neighbours' vectors. It can be a mean, an elementwise max after a small MLP ("pooling"), or even an LSTM run over the neighbours in random order.
- $$S(i)$$ is a **fixed-size random sample** of the neighbours (the paper used 25 at the first hop and 10 at the second). For one node that is at most $$25 + 25 \cdot 10 = 275$$ sampled neighbours, however many neighbours the nodes really have. Training can then run on mini-batches of nodes with their sampled neighbourhoods, like any other [[Stochastic Gradient Descent|SGD]] training.

What the model learns are the weights $$W$$, not one vector per node. So it can compute vectors for nodes, or whole graphs, that it has never seen, as long as their features and neighbours are known. This is called **inductive** learning, as opposed to the **transductive** setting in which all test nodes are present during training.

## Graph attention networks

In GCN the weight of a neighbour is fixed by the degrees. The **graph attention network** (GAT, Veličković et al., 2018) learns it from the features instead, with the mechanism of [[Attention]]. A neighbour that is irrelevant to node $$i$$ (a noisy link) can then be given a small weight, which a GCN cannot do. One layer has three steps.

First, every edge gets a score, computed from the vectors at its two ends with a learned vector $$a$$:

$$
e_{ij} = \mathrm{LeakyReLU}\big(a^\top [\, W h_i \Vert W h_j \,]\big) .
$$

Here $$W$$ is a learned matrix, $$\Vert$$ joins two vectors into one as in GraphSAGE, and the dot product with $$a$$ turns the result into one number. LeakyReLU is a ReLU that keeps a small part of negative values instead of setting them to 0 ([[Activation Functions]]). The score $$e_{ij}$$ is not the edge feature from before. Second, a [[Softmax]] over each node's neighbourhood turns the scores into weights that sum to 1:

$$
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in N(i) \cup \{i\}} \exp(e_{ik})} .
$$

Third, the node takes the weighted average of the transformed neighbours:

$$
h_i' = \sigma\Big(\sum_{j \in N(i) \cup \{i\}} \alpha_{ij} W h_j\Big) .
$$

This is attention with the scores restricted to edges: node $$i$$ attends only to its neighbours. As in a Transformer, several heads run in parallel and their outputs are concatenated.

**GATv2.** This kind of attention has a limit: all nodes rank the same neighbours in the same order. If neighbour 3 gets a higher weight than neighbour 4 from one node, it does so from every node linked to both. To see why, split $$a = [a_1 \Vert a_2]$$, so that the score is $$\mathrm{LeakyReLU}(a_1^\top W h_i + a_2^\top W h_j)$$. The first term belongs to node $$i$$, the second to the neighbour $$j$$. Say neighbour 3 contributes 1 and neighbour 4 contributes 0.5:

- A node whose own term is 2 compares $$2 + 1$$ with $$2 + 0.5$$, and prefers neighbour 3.
- A node whose own term is −1 compares $$-1 + 1$$ with $$-1 + 0.5$$, and also prefers neighbour 3.

The node's own term shifts all its scores by the same amount, and LeakyReLU is increasing, so the order never changes. GATv2 (Brody, Alon and Yahav, 2021) applies $$a$$ after the nonlinearity, $$e_{ij} = a^\top \mathrm{LeakyReLU}\big(W [\, h_i \Vert h_j \,]\big)$$, so the nonlinear function acts on sums in which node $$i$$ and neighbour $$j$$ are already mixed, and the ranking can depend on $$i$$. It costs about the same and did better than GAT across the datasets tested in the paper, so it is usually the one to try first.

**Which aggregator?** The choice limits what a GNN can tell apart. Compare a node with one neighbour whose vector is $$(1, 2)$$ and a node with three neighbours that all have the vector $$(1, 2)$$. The mean is $$(1, 2)$$ for both, and so is the maximum. The sums differ: $$(1, 2)$$ and $$(3, 6)$$. Xu et al. (2019) compared GNNs with the Weisfeiler–Lehman test, a classical procedure for finding out that two graphs are different. It gives every node a label and replaces it again and again by a new label for the pair "own label, labels of the neighbours". They showed that a message-passing GNN can never tell apart two graphs that this test cannot tell apart, and that a sum followed by an MLP, $$h_i' = \mathrm{MLP}\big((1 + \epsilon) h_i + \sum_{j \in N(i)} h_j\big)$$, can tell apart everything the test can. This layer is called **GIN**, and $$\epsilon$$ is a number, fixed or learned, that sets the weight of the node itself. A mean is still the right choice when the *proportion* of the kinds of neighbours matters more than their number.

## Node, edge and graph tasks

The node vectors after the last layer serve three kinds of task.

- **Node level.** Predict a class or a number for each node from its own $$h_i$$: the topic of a paper, whether an account is fake, the traffic at a road junction. For classification, a linear layer and a softmax turn $$h_i$$ into class probabilities, and the network is trained with cross-entropy on the labelled nodes.
- **Edge level.** Predict whether an edge exists or what type it has, from the two endpoints: $$\hat p_{ij} = \mathrm{sigmoid}(h_i^\top h_j)$$ is the predicted probability of an edge, or an MLP computes it from $$[h_i \Vert h_j]$$. This is **link prediction**. It is used to recommend friends or items and to find missing facts in knowledge graphs, whose edges are facts such as "Paris – capital of – France". The existing edges are the positive examples. With only these, a model that always answers "yes" would be perfect, so training also needs negative examples, pairs without an edge, drawn at random.
- **Graph level.** Predict one property of a whole graph, such as the solubility or toxicity of a molecule. A **readout** (global pooling) turns the set of node vectors into one vector, $$h_G = \sum_i h_i$$, or the mean, or the max, followed by an MLP. Since sum, mean and max ignore order, the prediction is permutation invariant. Some methods do this in stages: they merge groups of nodes into one node, so that the graph becomes smaller step by step, as an image does in the pooling layers of a CNN.

To train on several small graphs at once, they are treated as one large graph without edges between its parts. Its matrix $$A$$ has the small adjacency matrices along the diagonal and zeros elsewhere, so no messages pass from one graph to another. The readout is computed for each small graph separately.

## Depth and over-smoothing

A CNN works best with dozens of layers; a typical GNN uses two to four. The reason is that each layer averages a node with its neighbours, and repeated averaging erases differences.

Try it on the graph of Figure 1, with the plain mean and one number per node. Start from the first feature, $$(1, 0, 1, 2)$$ for nodes 1 to 4. In each step every node takes the mean of its own number and those of its neighbours. In step 1, node 1 gets $$(1 + 0)/2 = 0.5$$ and node 2 gets $$(1 + 0 + 1 + 2)/4 = 1$$:

| Step | Node 1 | Node 2 | Node 3 | Node 4 |
|---|---|---|---|---|
| 0 | 1 | 0 | 1 | 2 |
| 1 | 0.5 | 1 | 0.5 | 1 |
| 2 | 0.75 | 0.75 | 0.75 | 1 |
| 3 | 0.75 | 0.81 | 0.75 | 0.88 |

The gap between the largest and the smallest value goes from 2 to 0.5, 0.25 and about 0.13. After step 6 it is below 0.02, with all four nodes near 0.8. A classifier that sees only these numbers can no longer tell the nodes apart. This is **over-smoothing** (Li, Han and Wu, 2018).

**For the GCN.** Ignore the weights and nonlinearities, and $$L$$ layers compute $$\hat A^L X$$. What happens for large $$L$$ depends on the eigenvalues of $$\hat A$$ ([[Eigenvalues and Eigenvectors]]). For a connected graph, one in which every node can be reached from every other, the largest is 1, with an eigenvector proportional to $$(\sqrt{\tilde d_1}, \dots, \sqrt{\tilde d_n})$$. Every other eigenvalue has an absolute value below 1; in the example they are 0.5, 0.5 and −0.25. Each multiplication by $$\hat A$$ shrinks the parts of $$X$$ along all other eigenvectors, by a factor of at least 2 in the example. So as $$L$$ grows, only the part along the first eigenvector is left. Every node's vector becomes the same vector multiplied by $$\sqrt{\tilde d_i}$$. The vectors then differ only by the nodes' degrees, and nothing of the original features of a single node is left.

<figure class="nb-fig">
<img src="/assets/img/notebook/graph-neural-networks-karate.png" alt="Three panels. a: the karate club network, 34 nodes and 78 edges, coloured blue or orange by faction, with the two leaders ringed; the blue and orange nodes form two loosely connected groups. b: a scatter plot of the two outputs of an untrained three-layer GCN, with orange nodes along a line in the upper left and blue nodes in the lower right; a text box gives 97% linear separation for this seed, 91% median over 200 seeds and 59% for random points. c: mean cosine similarity between members against the number of propagation steps k on a log scale from 1 to 128; the same-club curve rises from 0.23 and the different-club curve from 0.05, the shaded gap between them is largest at k = 3 and both reach 1 by about k = 30." loading="lazy">
<figcaption>Figure 3. Zachary's karate club. (a) The friendship graph; colour shows which faction each member joined when the club split, and the rings mark the two leaders in conflict. (b) The two outputs of a GCN with random, untrained weights: a straight line already separates 97% of the members. (c) Over-smoothing: the average cosine similarity between two members after k multiplications by Â, without weights. After a few steps the vectors of members of the same faction are more alike than those of different factions, but by k ≈ 30 all are almost the same. <a href="#figure-3-numbers">All the numbers</a>
<span class="nb-credit">Data: Zachary (1977), via networkx. Figure drawn for this notebook.</span></figcaption>
</figure>

Figure 3c measures this on the karate club. After one step, members of the same faction have mean cosine similarity 0.23 and members of different factions 0.05. At three steps the numbers are 0.70 and 0.31. This is the largest gap, 0.39, so here the two factions are easiest to tell apart. By 16 steps they are 0.99 and 0.94, and by 32 steps both averages round to 1.00 (the least similar pair is at 0.99). A few rounds of averaging help, because friends are mostly in the same faction. After many rounds the difference between the factions is averaged away too.

Several remedies slow this down. [[Residual Connections]], $$H^{(l+1)} = \sigma(\hat A H^{(l)} W^{(l)}) + H^{(l)}$$, add each node's old vector again after every layer; the GCN paper used them in its own experiments with deeper networks. "Jumping knowledge" concatenates the outputs of all layers, so the early, less averaged vectors are still available at the end. Other methods normalize the node vectors so that they stay different, or remove random edges during training, so that less is averaged.

A related problem is **over-squashing**. The number of nodes within $$L$$ hops can grow exponentially: if every node has 10 neighbours, up to about $$10^L$$ nodes lie $$L$$ hops away. What all of them send has to fit into a vector of fixed size, often through a few edges, so most of it is lost.

## Transformers are GNNs on a complete graph

Compare GAT with the self-attention of the [[Transformer]]. Self-attention computes, for every token $$i$$, a softmax-weighted average of the value vectors of *all* tokens, with weights from query–key dot products. That is a message-passing layer on the **complete graph**, in which every token is linked to every token including itself, with dot-product attention as the edge weight. Causal masking turns the complete graph into a directed one in which each token receives messages only from earlier tokens. And like any GNN layer, self-attention without position information is permutation equivariant: shuffle the tokens and the outputs are shuffled the same way.

This explains a design choice of Transformers. In a sentence the words have an order, and in an image the patches have places in a grid. In the complete graph every token is linked to every other in the same way, so neither the order nor the grid can be seen from the edges. It has to be added separately, as a [[Positional Encoding]].

Graphs can be treated in the same way. **Graph Transformers** let every node attend to all nodes of the graph. Each node then gets information from every other directly, which avoids over-squashing. But the edges must now be told to the model separately. One way is a positional encoding for each node, made from the eigenvectors of the graph Laplacian with the smallest eigenvalues: linked nodes have similar entries in these vectors, as neighbouring positions have similar values in a slow sine wave. Another way, used in the model Graphormer, adds to each attention score a learned number that depends on how many edges the shortest path between the two nodes has.

The disadvantage is the cost. Attention on the complete graph needs one weight for every pair of nodes, $$n^2$$ in total. For a text of 512 tokens these are about 262,000, which is no problem. For a graph with a billion nodes they would be $$10^{18}$$, which is impossible. Message passing needs only one message per edge in each direction. So a GNN is told which nodes may exchange information, while a Transformer learns from the data which pairs matter, at a higher cost.

## In practice

- **Libraries.** PyTorch Geometric and DGL store a graph as a table with two rows and one column per edge: the sender on top, the receiver below. To aggregate, they compute one message per column and add it to the sum of its receiver. This operation is called scatter-add. PyTorch Geometric is the one under active development; DGL has had no release since 2024.
- **Start with baselines**, simple methods to compare with. One is an MLP that sees only the features of each node and no edges. Another is label propagation, which passes the known labels along the edges, without any learning and without the features. Both are cheap and sometimes hard to beat. If a GNN is not better than both, it gains nothing from combining features and edges.
- **Homophily.** A graph is called **homophilous** if linked nodes are mostly of the same kind, as friends in the karate club are. The GCN relies on this, because it averages a node with its neighbours. In a **heterophilous** graph the links mostly join different kinds, such as buyers and sellers. Averaging then mixes the two kinds, and it becomes harder to tell them apart. Models that keep the node and its neighbours separate (GraphSAGE's concatenation), or a plain MLP, can do better there.
- **Splits.** In transductive node classification the test nodes and their edges are visible during training, only their labels are hidden; report which setting you use. For link prediction, remove the test edges from the graph used for message passing, or the model already sees the edges it is supposed to predict.
- **Scale.** For a small graph, every training step can use the whole graph. Large graphs need another way: sampling neighbours as in GraphSAGE, or training on one part of the graph at a time. A third way is to compute $$\hat A^k X$$ once, for a small $$k$$ such as 2, and then train an MLP on the rows of the result. After that the graph is no longer needed, and on homophilous graphs this works well, although it has no learned weights between the averaging steps.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Two linked nodes have 3 and 5 neighbours. What weight does the GCN give the message along their edge?</summary>

Counting the node itself, the degrees are $$\tilde d = 3 + 1 = 4$$ and $$5 + 1 = 6$$, so the weight is $$1/\sqrt{4 \cdot 6} = 1/\sqrt{24} \approx 0.204$$, the same in both directions because $$\hat A$$ is symmetric.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A two-layer GCN predicts the label of node $$v$$. Which nodes can affect the prediction, and why not simply use 30 layers to see the whole graph?</summary>

Only nodes within two hops of $$v$$: each layer reaches one hop further. Thirty layers of averaging would over-smooth: after so many multiplications by $$\hat A$$, all node vectors are nearly multiples of one and the same vector, and the classifier can no longer separate them (Figure 3c reaches similarity 1.00 by about 30 steps on the karate club). Use few layers, or add residual connections or one of the other remedies if the prediction needs information from far away.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Viewed as a GNN, on what graph does the causal self-attention of a decoder-only Transformer pass messages, and with what edge weights?</summary>

On a directed graph in which token $$i$$ receives messages from every token $$j \le i$$, itself included (the complete graph cut down by the causal mask). The edge weights are the softmax-normalized scaled dot products $$q_i^\top k_j / \sqrt{d_k}$$, and the messages are the value vectors $$v_j$$, as in a GAT layer with a different score function. Order enters only through the positional encoding.

</details>

## Learn more

- Kipf and Welling, [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) (ICLR 2017): the GCN layer, its derivation from spectral filters, and the karate-club and citation-network experiments.
- Hamilton, Ying and Leskovec, [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216) (NeurIPS 2017): GraphSAGE, neighbour sampling and the aggregators.
- Veličković et al., [Graph Attention Networks](https://arxiv.org/abs/1710.10903) (ICLR 2018): attention over neighbourhoods, with multi-head attention.
- Brody, Alon and Yahav, [How Attentive are Graph Attention Networks?](https://arxiv.org/abs/2105.14491) (ICLR 2022): why GAT ranks neighbours the same way for every node, and GATv2.
- Sanchez-Lengeling et al., [A Gentle Introduction to Graph Neural Networks](https://distill.pub/2021/gnn-intro/) (Distill, 2021): an interactive tour of graphs as data, message passing and readout.
- William L. Hamilton, [Graph Representation Learning](https://www.cs.mcgill.ca/~wlh/grl_book/) (2020): a short book covering node embeddings, GNNs, their theory and generative models of graphs.

<div class="nb-fignote" id="figure-3-numbers" markdown="1">

**Figure 3: all the numbers.** Zachary's karate club.

(b) The two outputs of a three-layer GCN with random weights (Glorot initialization, tanh) and one-hot inputs. A straight line separates the factions with 97% of members correct for this seed and 91% (median) over 200 seeds, against 59% for random points; the graph structure alone does this.

(c) Over-smoothing: the rows of Âᵏ (k propagation steps applied to one-hot inputs) compared by cosine similarity. A few steps make members of the same faction more alike than members of different factions; the gap is largest at k = 3, and by k ≈ 30 every member looks the same.

</div>
