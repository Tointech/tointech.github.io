---
title: Mechanistic Interpretability
updated: 2027-01-02
order: 2
tags: [interpretability, llms]
aliases: [Superposition, Sparse Autoencoders, Circuits, Activation Patching, Logit Lens]
---

> **Why it matters.** Ask a language model how it added two numbers and it describes the method from school. Look inside, and you find it did something else. Mechanistic interpretability tries to read the algorithm from the network itself, the way one would take apart a machine without a manual. If it works, we could check *why* a model gives an answer, find a hidden goal, or repair a fault at its source. It already works for small pieces. This note shows the main ideas, the best examples, and how much to believe.

**Builds on:** [[Interpretability]] · [[Transformer]] · [[Attention]] · [[Embeddings]]<br>**Leads to:** [[AI Safety and Alignment]] · [[Hallucination and Grounding]] · [[In-Context Learning]]
{: .nb-path}

## What a model does and what it says it does

Researchers at Anthropic traced how their language model Claude 3.5 Haiku computes 36 + 59 (Lindsey et al., 2025). They found two paths that run side by side:

| Path | What it works out | Result |
|---|---|---|
| rough | about 36 plus about 60 | "somewhere near 92" |
| exact, last digit only | something ending in 6 plus something ending in 9 | "ends in 5" |
| both together | the number near 92 that ends in 5 | **95** |

The rough path is not exact, so it gives 92 and not 95. That is enough: the numbers ending in 5 are 85, 95, 105 and so on, and only 95 is near 92.

Then they asked the model how it had done it. It answered that it added the ones, *carried the 1*, and added the tens. That is how people explain addition in the texts it has read. It is not what happened inside.

So a model's own explanation is not enough ([[Interpretability]] has more examples). We need to look.

## Watching an answer take shape

A [[Transformer]] keeps one vector per token and passes it upwards through the layers. Each layer reads the vector and *adds* something to it. This running sum is called the **residual stream**. After the last layer, the vector is compared with one stored vector for every token the model knows, and [[Softmax]] turns these scores into a probability for every possible next token.

Nothing stops us from doing that last step early. Take the half-finished vector from a layer in the middle, say layer 12, apply the last step to it as if the network ended there, and see which word gets the highest probability. That is the **logit lens**. It often gives nonsense for the lower layers, the ones near the input, because the last step was only trained to read the output of the last layer. The **tuned lens** therefore learns a small correction for each layer, which turns its vector into the form that the last step expects.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-logit-lens.png" alt="Two tables of words. Columns are the input tokens new simple network architecture, the Transformer. Rows are layers from input at the bottom to output at the top. In the upper table, logit lens, all rows below layer 21 show the same meaningless symbols. In the lower table, tuned lens, sensible words such as method and that appear from about layer 9, and the final answers become darker, more probable, towards the top." width="470" loading="lazy">
<figcaption>Figure 1. What a small language model would say if it had to stop at each layer. Read a column from bottom to top. Darker: more certain. Above: logit lens. Below: tuned lens, which can read the lower layers too. The word "Transformer" is split into the tokens "Trans" and "former". In the column "Trans", the right next token "former" appears only near the top.
<span class="nb-credit">Source: Belrose et al. (2023), <a href="https://arxiv.org/abs/2303.08112">Eliciting Latent Predictions from Transformers with the Tuned Lens</a>. CC BY 4.0.</span></figcaption>
</figure>

The lens shows *when* the model settles on an answer. It does not show how. For that, we have to know what the numbers in the vector mean.

## Where does a part light up?

Pictures are the easiest place to start, because we can *see* what a part reacts to. A [[Convolutional Neural Networks|convolutional network]] consists of channels. Each channel gives one number for every place in the photo, and a high number means that the channel has found what it reacts to. Lay these numbers over the photo as a heat map, and you see where the channel is active.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-activation-maps.png" alt="A photo of a puppy and a kitten, and twelve copies with heat maps in four columns, layer 1 to layer 4. Layer 1: thin bright spots along edges. Layer 2: outlines of the heads. Layer 3: one map glows on the dog's eye, one on its nose, one on the mouth of both animals. Layer 4: two maps cover the dog's head, one covers the kitten." width="640" loading="lazy">
<figcaption>Figure 2. Twelve of the channels of ResNet-50, a convolutional network trained to name the object in a photo. Each map is bright where the channel is active. From left to right, edges become outlines, then an eye, a nose, a mouth, and finally "dog's head" and "kitten". Nobody told the network to look for eyes: in training it was given only photos and the names of the objects in them. (Layers 1 to 3: the channels with the highest peaks, leaving out those that peak at the border. Layer 4: the two that count most for Labrador and the one that counts most for tiger cat. Computed for this notebook.)
<span class="nb-credit">Source: photo from Olah et al. (2017), <a href="https://distill.pub/2017/feature-visualization/">Feature Visualization</a>, Distill. CC BY 4.0.</span></figcaption>
</figure>

A **class activation map** (CAM) is the weighted sum of the last column for one class. [[Interpretability#Smoothing and class activation maps|Interpretability]] has one that you can build up channel by channel. It says where the network looked. Mechanistic interpretability asks the next question: what *is* each of these channels looking for?

A heat map shows *where*. To see *what*, start from a picture of random pixels and change it step by step until the channel is as active as possible. The result shows what the channel reacts to. This is called **feature visualization**. Put the two together:

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-neurons-dog-cat.jpg" alt="The photo of puppy and kitten. Beside it, four generated pictures of dog heads under the title neurons supporting Labrador retriever, and four of cat-like faces, fur and spots under neurons supporting tiger cat. Below each is a small grey map with light or dark squares where the neuron has an effect." width="640" loading="lazy">
<figcaption>Figure 3. Why does this network prefer "Labrador" to "tiger cat"? Top: what each neuron looks for. Below: where in the photo it speaks for the dog (light) or for the cat (dark). Floppy ears and a muzzle win.
<span class="nb-credit">Source: Olah et al. (2018), <a href="https://distill.pub/2018/building-blocks/">The Building Blocks of Interpretability</a>, Distill, cropped. CC BY 4.0.</span></figcaption>
</figure>

## What are the parts?

So far it looks as if every neuron had one meaning. Try a few more, and this breaks down. Here are pictures made to excite one other neuron.

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-polysemantic-neuron.jpg" alt="Three square images generated to excite one neuron: the first is full of cat faces, the second shows the curved bodies and windows of cars seen from the front, the third shows furry cat legs and bodies." width="600" loading="lazy">
<figcaption>Figure 4. Three pictures that excite the same neuron: cat faces, fronts of cars, cat legs.
<span class="nb-credit">Source: Olah et al. (2020), <a href="https://distill.pub/2020/circuits/zoom-in/">Zoom In: An Introduction to Circuits</a>, Distill. CC BY 4.0.</span></figcaption>
</figure>

Such a neuron is **polysemantic**: it has several unrelated meanings. When it is active, we cannot tell whether it has seen a cat or a car. So reading neurons one by one is not enough. Researchers now work with a different picture, shown in three steps in Figure 5.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-three-ideas.png" alt="Three panels. Linear representation hypothesis: three coloured arrows from one point. Superposition: a small network whose two middle neurons each contain several colours. Sparse dictionary learning: the two mixed neurons are expanded to three neurons of one colour each, and then mixed again." width="560" loading="lazy">
<figcaption>Figure 5. Colours are meanings. Left: a meaning is a direction, not a neuron. Middle: there are more meanings than neurons, so each neuron carries a mixture. Right: a wider layer can separate them again.
<span class="nb-credit">Source: Sharkey et al. (2025), <a href="https://arxiv.org/abs/2501.16496">Open Problems in Mechanistic Interpretability</a>. CC BY 4.0.</span></figcaption>
</figure>

**A feature is a direction.** You know this from [[Embeddings|word vectors]]: "royal" or "plural" is a direction in the space, and a vector can have a little or a lot of it. One such meaning is called a **feature**. The numbers that a layer outputs also form a vector, its **activation**. To read how strongly a feature is present, take the dot product of the activation with the feature's direction, an arrow of length 1. If the direction is $$(0.6, 0.8)$$, the activation $$(3, 4)$$ reads $$0.6 \cdot 3 + 0.8 \cdot 4 = 5$$, a lot of it, and $$(4, -3)$$ reads $$2.4 - 2.4 = 0$$, none.

**Superposition.** In a plane, at most 2 directions can be perpendicular to each other, and in a room at most 3. A layer with 1,000 numbers has room for 1,000 perpendicular directions. Perpendicular directions are convenient, because adding one feature does not change the reading of another. Yet such a layer seems to store many more than 1,000 features, by letting the directions be *almost* perpendicular. How can that work? Try it with only two dimensions.

<figure class="nb-fig">
<div class="nb-widget" data-widget="superpose" data-config='{"n": 5, "k": 1}'></div>
<figcaption>Try it: five features share two dimensions. With one active at a time, every feature is read correctly. Now make two active at once: the sum (orange, dashed) points between them, and the reading fails. A feature counts as on above the dashed line at 0.6.</figcaption>
</figure>

**By hand.** The five arrows in the widget all have length 1. They share the full circle equally, so neighbours are $$360^\circ / 5 = 72^\circ$$ apart. The dot product of two arrows of length 1 is the cosine of the angle between them. If only feature 1 is on, it reads $$\cos 0^\circ = 1$$, and its neighbour 2 reads $$\cos 72^\circ = 0.31$$: a little noise, below the line at 0.6. If 1 and 3 are both on, the activation is the sum of their two arrows, and the readings add up too. Feature 2, which is $$72^\circ$$ from each of them, reads $$0.31 + 0.31 = 0.62$$ and seems to be on, although it is not. Feature 1 itself gets 1 from its own arrow and $$\cos 144^\circ = -0.81$$ from arrow 3, which is $$2 \cdot 72^\circ = 144^\circ$$ away. It reads $$1 + \cos 144^\circ = 0.19$$ and seems to be off.

So superposition works **if few features are active at the same time**. That is true for meanings: this sentence is not about cats, cars, Vietnam and tax law at once. And with many dimensions the noise is much smaller. Two random directions in 512 dimensions have a cosine of typically only $$1/\sqrt{512} \approx 0.04$$ ([[Dot Product and Norms]]), compared with 0.31 for the neighbours above.

## Sparse autoencoders pull the features apart

If meanings are mixed, we can train a second, small network to unmix them. A **sparse autoencoder** (SAE) rewrites an activation as a sum of *few* items from a long list. The list is called the **dictionary**. Each of its entries is one direction, and the hope is that each entry is one feature. "Sparse" means that most entries are not used for a given activation.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-sae-overview.png" alt="Three steps. A language model runs on a text corpus and activations are sampled between its blocks. A sparse autoencoder turns the activation vector into a longer list of mostly empty coefficients and back. A table then names each feature with a score, for example words ending in ing, 0.56, and chemistry terms, 0.38." width="640" loading="lazy">
<figcaption>Figure 6. Record the activations (a), learn a dictionary in which few entries are active at a time (b), then look at the texts that switch an entry on, and give it a name (c).
<span class="nb-credit">Source: Cunningham et al. (2023), <a href="https://arxiv.org/abs/2309.08600">Sparse Autoencoders Find Highly Interpretable Features in Language Models</a>. CC BY 4.0.</span></figcaption>
</figure>

An SAE works in two steps. First it reads the activation $$h$$ and writes a longer list $$f$$ with one number per dictionary entry. Each number says how strongly that entry is present, and most of them are zero. Then it rebuilds the activation from the list. The rebuilt version is called $$\hat h$$:

$$
f = \mathrm{ReLU}(W_e h + b_e), \qquad \hat h = W_d f + b_d .
$$

The matrices $$W_e$$, $$W_d$$ and the offsets $$b_e$$, $$b_d$$ are learned. The ReLU turns negative numbers into zero, which is how an entry is switched off. Each column of $$W_d$$, kept at length 1, is one feature direction, so $$W_d f$$ adds up the directions of the active entries, each multiplied by its number in $$f$$.

Training has two goals: rebuild the activation well, and use few entries. The loss has one term for each. The first is the squared length of the difference between the activation and its rebuilt version. The second is the sum of all numbers in the list, and the number $$\lambda$$ sets how much it counts:

$$
\mathcal{L} = \lVert h - \hat h \rVert^2 + \lambda \sum_i f_i .
$$

**By hand.** Why does the second term find the right parts? Let the dictionary contain the directions $$(1,0)$$, $$(0,1)$$ and the diagonal $$(0.71, 0.71)$$. The activation $$(1, 1)$$ can be rebuilt in two ways:

- with the first two directions, each with the number 1. The sum of the numbers, which is the price, is $$1 + 1 = 2$$;
- with the diagonal alone, with the number 1.41, since $$1.41 \times 0.71 \approx 1$$. The price is $$1.41$$.

Both rebuild the activation, so the first term of the loss cannot choose between them. The second term can. With $$\lambda = 0.1$$ it adds $$0.1 \cdot 2 = 0.2$$ for the first way and $$0.1 \cdot 1.41 = 0.141$$ for the second. So it prefers *one* entry that fits to two that happen to add up.

**What comes out?** In Claude 3 Sonnet, a large language model that can also read images, an SAE found millions of features (Templeton et al., 2024). One is active for the Golden Gate Bridge, in several languages and even in photos, although the SAE was trained on text only. The model also uses this feature. When the researchers fixed it at ten times the highest value it normally reaches and asked the model what it was, it said that it *was* the Golden Gate Bridge.

The same works for pictures. Here an SAE was trained on [[CLIP]], a network trained to tell which caption belongs to which image.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-sae-photos.jpg" alt="Eight groups of four photos with coloured squares where a feature is active: the word Rock on signs and shirts, black and white stripes, mobile phones in use, paw prints, cigarettes, bridges over water, container ships, and blurry photos." width="640" loading="lazy">
<figcaption>Figure 7. Eight features out of the 24,576 entries of the dictionary, each with four photos that switch it on. Yellow: most active. Look at the paw prints: painted on a helmet, printed on a ball, sewn on a sleeve. The photos share no pixels, only the idea.
<span class="nb-credit">Source: Stevens et al. (2025), <a href="https://arxiv.org/abs/2502.06755">Interpretable and Testable Vision Features via Sparse Autoencoders</a>. CC BY 4.0.</span></figcaption>
</figure>

## Testing a feature by changing it

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-sae-sand.jpg" alt="A beach photo in four steps. Original prediction: patches at the bottom right are labelled sand in yellow. Input image with these patches marked. Four example photos in which the found feature is active on sand. Modified prediction after suppressing the feature: the former sand patches are now labelled earth or sea, the rest is almost unchanged." width="640" loading="lazy">
<figcaption>Figure 8. From left to right: a network that labels every patch of a photo calls part of the beach sand. Which feature is active there? Its other examples show sand too. Switch it off everywhere, and the sand turns into "earth" and "sea", while sky and mountains stay almost as they were.
<span class="nb-credit">Source: Stevens et al. (2025), <a href="https://arxiv.org/abs/2502.06755">Interpretable and Testable Vision Features via Sparse Autoencoders</a>. CC BY 4.0.</span></figcaption>
</figure>

The bridge and the beach show the most important rule of the field. That a feature is active *together with* a behaviour proves little. **Change it, and see whether the behaviour changes.**

The standard tool is **activation patching**. It needs two prompts that differ in one point, so that their right answers differ too. For example:

- clean: "When *John* and Mary went to the store, Mary gave a drink to ...", where the right name is John;
- corrupted: "When *Bob* and Mary went to the store, Mary gave a drink to ...", where the right name is Bob.

Then:

1. Run the model on the clean prompt and save the activations, that is, the outputs of all its parts.
2. Run it on the corrupted prompt, but replace one activation by the saved one. This can be the output of one **attention head**, one of the units in a layer that each copy information from some tokens to others ([[Attention]]).
3. Look at the answer. If it turns back from Bob to John, that place carried the information about the name.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-activation-patching.png" alt="Left: two grids of activations. The clean run on John and Mary is green, the corrupted run on Bob and Mary is red. One green activation is copied into the red grid and the output is observed. Right: a heat map with layers and attention heads; only a few cells are strongly coloured." width="620" loading="lazy">
<figcaption>Figure 9. (a) One activation from the clean run (green) is placed into the corrupted run (red). (b) Repeat for every attention head of the network. Each cell is one head, and a strong colour means that patching it changed the answer a lot. Most cells are pale, so only a few heads matter for this task.
<span class="nb-credit">Source: Zhang and Nanda (2023), <a href="https://arxiv.org/abs/2309.16042">Towards Best Practices of Activation Patching in Language Models</a>. CC BY 4.0.</span></figcaption>
</figure>

**By hand.** Measure how strongly the model prefers John to Bob by the score it gives John minus the score it gives Bob (the logits, before the softmax). Say this is 3 in the clean run, −1 in the corrupted run, and 2 after patching one head (invented numbers). The two runs are $$3 - (-1) = 4$$ apart, and the patch moves the value from −1 up to 2, which is 3 of these 4. So this head restores

$$
\frac{\text{patched} - \text{corrupted}}{\text{clean} - \text{corrupted}} = \frac{2 - (-1)}{3 - (-1)} = 0.75
$$

of the behaviour. A result of 0 would mean that patching this head changes nothing, and 1 that this head alone brings back the whole behaviour.

## Circuits

A **circuit** is a group of parts that together carry out one task. In an image network one can see it.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-car-circuit.jpg" alt="Three pictures on the left, windows, car body and wheels, each with a small red and blue grid of weights. Windows: red at the top, blue at the bottom. Car body: red, mostly at the bottom. Wheels: blue at the top, red at the bottom. Curved lines lead to a car detector on the right." width="620" loading="lazy">
<figcaption>Figure 10. A car detector and the three neurons it is built from. The grids are the real weights between each of them and the car detector, one square per position. Red is a positive weight: seeing this part here raises the detector's output. Blue is a negative weight: seeing it here lowers the output. So the detector responds most to windows above and wheels below.
<span class="nb-credit">Source: Olah et al. (2020), <a href="https://distill.pub/2020/circuits/zoom-in/">Zoom In: An Introduction to Circuits</a>, Distill. CC BY 4.0.</span></figcaption>
</figure>

In language models, the simplest famous circuit is built around the **induction head**. This attention head looks for an earlier place where the current word appeared, and copies what came next. If "Mr Dursley" appeared earlier in a text and the text now reaches "Mr" again, the head predicts "Dursley". It is part of how models [[In-Context Learning|learn from the prompt]].

A larger circuit that has been studied closely completes the sentence *"When Mary and John went to the store, John gave a drink to ..."* in GPT-2 small, a language model from 2019 with 12 layers of 12 attention heads. The right answer is Mary, because John is the one who gives. The circuit found inside the network uses 26 of the 144 heads.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-ioi-circuit.png" alt="Diagram. The sentence runs down the left side with Mary, John, went, the second John and the last word to marked. Duplicate token heads, previous token heads and induction heads notice that John appears twice. They feed S-inhibition heads, which act on the name mover heads. Name movers copy Mary to the output. Backup and negative name movers are drawn beside them." width="640" loading="lazy">
<figcaption>Figure 11. Read it from left to right as three instructions. Which name appears twice? (pink, beige, yellow) Do not look at that one. (grey) Copy the name that is left. (turquoise) The labels in the boxes are the names the authors gave to each group of heads. The small numbers say where a head sits: 9.6 would be layer 9, head 6.
<span class="nb-credit">Source: Wang et al. (2022), <a href="https://arxiv.org/abs/2211.00593">Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small</a>. CC BY 4.0.</span></figcaption>
</figure>

This is an algorithm that a person can follow, found inside a network that nobody programmed. The authors tested it. They measured how strongly the model prefers Mary to John, and with all other heads switched off the circuit keeps 87% of this preference. They also met a surprise. When they removed the main copying heads, others that had been quiet took over. Removing a part and seeing *no* change therefore does not prove that the part was idle.

Large models have far too many parts to trace by hand. **Attribution graphs** do it automatically for one prompt at a time. Their parts are features like those of an SAE, not heads, and an arrow in the graph says how much one feature raised or lowered another. Ask Claude 3.5 Haiku for the capital of the state that contains Dallas, and the graph shows a step in the middle that is never written down: *Dallas → Texas → Austin*. To test this, the researchers switched the "Texas" features off inside the model and switched on those of another state. The prompt still said Dallas, but the answer changed to the capital of the new state:

| Replace the "Texas" features by those of | The model answers |
|---|---|
| (nothing changed) | Austin |
| California | Sacramento |
| Georgia | Atlanta |

The authors are frank about the limits: such a graph gave them a satisfying explanation for about a quarter of the prompts they tried.

## How far can we trust it?

It is easy to see patterns in a machine with billions of parts. Three results show why caution is needed.

**1. Features are not always the best tool.** If you want to detect something, say whether a text is a complaint, do SAE features help? One can train a small classifier, a probe, on the long list $$f$$ that the SAE writes, or directly on the activation $$h$$ without any SAE. Figure 12 compares the two by **AUC**, the chance that the classifier gives a higher score to a random text with the property than to a random text without it: 0.5 is guessing, 1 is perfect ([[Evaluation Metrics]]).

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-sae-probes.png" alt="Bar chart of test AUC for logistic regression and an SAE probe under five conditions. Standard 0.94 against 0.91, data scarcity 0.84 against 0.80, class imbalance 0.93 against 0.90, label noise 0.83 against 0.81, out of distribution 0.83 against 0.72. Logistic regression is ahead each time." width="480" loading="lazy">
<figcaption>Figure 12. Detecting properties of text on 113 datasets. A plain [[Logistic Regression|logistic regression]] on the raw activations (red) beats one on SAE features (blue) on average, in every setting. With plenty of clean data (Standard) the AUC is 0.94 against 0.91. The gap is widest at 0.83 against 0.72 for OOD (out of distribution), where the test texts are of another kind than the training texts.
<span class="nb-credit">Source: Kantamneni et al. (2025), <a href="https://arxiv.org/abs/2502.16681">Are Sparse Autoencoders Useful? A Case Study in Sparse Probing</a>, cropped, with an empty column cleared. CC BY 4.0.</span></figcaption>
</figure>

**2. A feature that reads well may say nothing about the model.** Heap et al. (2025) trained SAEs on networks with *random* weights, which have learned nothing. Then they scored the features in the usual automatic way. A language model reads some texts that switch a feature on and writes a short description of it. It then uses the description to predict which new texts will switch the feature on. The more often it is right, the better the feature counts as understood.

<figure class="nb-fig">
<img src="/assets/img/notebook/mechanistic-sae-random.png" alt="Eight ROC plots for layers 1 to 29. The grey curve of the trained model and the coloured curves of random models lie close together, far above the diagonal; in later layers the random ones are higher. The black control curve follows the diagonal. AUC: trained 0.79, random variants 0.87 to 0.88, control 0.50." width="560" loading="lazy">
<figcaption>Figure 13. How well automatic descriptions of the features predict when they are active; higher curves are better. The trained network (grey, AUC 0.79) does no better than the random ones (colours, 0.87 to 0.88). The black control curve is guessing (0.50). A random network still turns the same word into the same activations each time, so its features can follow words and patterns of the text, and these are easy to describe.
<span class="nb-credit">Source: Heap et al. (2025), <a href="https://arxiv.org/abs/2501.17727">Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers</a>. CC BY 4.0.</span></figcaption>
</figure>

**3. The answer depends on asking the right question.** A small network was trained only to predict legal moves in the board game Othello, which two players play with black and white discs on 8 × 8 squares. It saw only lists of moves, never a board. Does it keep a picture of the board inside? Researchers trained probes to read from its activations what lies on each square:

| What the reader looks for | Method | Squares read correctly |
|---|---|---|
| black, white or empty | straight-line (linear) | 74% |
| black, white or empty | curved (nonlinear) | 98% |
| **mine, yours** or empty | straight-line (linear) | **99.5%** |

A linear probe can only read features that are directions; a nonlinear one can also read more complicated patterns. The linear probe did much worse at first, so the board seemed to be stored in a complicated way (Li et al., 2022). Then Nanda et al. (2023) noticed that the network does not store the colours. It stores "mine" and "yours", seen from the player whose turn it is. The players take turns, so a black disc is "mine" before one move and "yours" before the next. No single direction can stand for "black". Asked for "mine" and "yours", a linear probe reads 99.5% of the squares. A failed search may say more about the question than about the network.

**Before you believe a claim, check four things.**

1. Did they *change* the part, or only watch it?
2. Did they compare with a random network and with a simple baseline?
3. Do the examples come from a fixed procedure, or were the nicest ones picked?
4. How much of the behaviour is explained, and what happens to the rest?

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A neuron responds to legal texts and to pictures of dogs. Is the network broken?</summary>

No. This is what superposition predicts: there are more features than neurons, so features are directions spread over many neurons, and one neuron takes part in several of them. Features that share a neuron disturb each other only when both are on. Legal texts and dogs rarely appear together, so this seldom happens (see [What are the parts?](#what-are-the-parts)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Four directions in a plane are 90° apart, so 1 and 3 are opposite. What do features 1 and 3 read when both are on?</summary>

Each reads 1 from its own arrow and $$\cos 180^\circ = -1$$ from the other: $$1 + \cos 180^\circ = 0$$. They cancel, and the layer looks as if nothing were on. Opposite directions can be shared only by features that never occur together (see [What are the parts?](#what-are-the-parts)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A head is always active when the model makes a grammar mistake. A colleague concludes that it causes the mistakes. What would you do?</summary>

Intervene. Patch the activation of this head from a run without the mistake and measure how much of the correct behaviour returns. If nothing changes, the head may still matter: in the circuit for Mary and John, other heads took over when the main ones were removed. Look for such backup heads before you call it irrelevant (see [Testing a feature by changing it](#testing-a-feature-by-changing-it)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An SAE on your model gives features with clear names. Which comparison tells you whether they reflect something the model has *learned*?</summary>

Train the same SAE on the same architecture with random weights and score both in the same way. If both score equally well, the score does not show that anything was learned. Then change a feature and see whether the output follows (see [How far can we trust it?](#how-far-can-we-trust-it)).

</details>

## Learn more

- Neel Nanda, [Getting started in mechanistic interpretability](https://www.neelnanda.io/mechanistic-interpretability/getting-started): the usual entry point, with exercises.
- [Neuronpedia](https://www.neuronpedia.org/): browse real features of open models, and turn them up or down yourself.
- Olah et al., [Feature Visualization](https://distill.pub/2017/feature-visualization/) (2017), and [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/) (2018), where you can move the mouse over the puppy yourself.
- Olah et al. (2020), [Zoom In](https://distill.pub/2020/circuits/zoom-in/): circuits in an image network, with beautiful pictures.
- Elhage et al. (2022), [Toy Models of Superposition](https://arxiv.org/abs/2209.10652): when and why networks pack features together.
- Templeton et al. (2024), [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/): millions of features in a large model, the bridge among them.
- Lindsey et al. (2025), [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html): addition, Dallas, rhymes and more, with a section on limits.
- Olsson et al. (2022), [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895), and Li et al. (2022), [Othello-GPT](https://arxiv.org/abs/2210.13382), with [the follow-up by Nanda et al. (2023)](https://arxiv.org/abs/2309.00941).
- Sharkey et al. (2025), [Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496): what nobody can do yet.
