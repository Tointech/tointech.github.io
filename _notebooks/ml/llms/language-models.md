---
title: Language Models
updated: 2026-12-27
order: 1
tags: [llms, nlp]
aliases: [Language Model, Next-Token Prediction, Perplexity]
---

> **Why it matters.** A language model assigns a probability to every possible piece of text, and it does so by answering one question over and over: *what comes next?* Trained with nothing but next-token cross-entropy on enough text, that single objective gives you autocomplete, translation, code generation and chat assistants. Every other note in this chapter is about how to train, shape or use such a model.

**Builds on:** [[Random Variables and Distributions]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]] · [[Softmax]] · [[Embeddings]] · [[RNN]] · [[Transformer]]<br>**Leads to:** [[Tokenization]] · [[Pretraining and Scaling Laws]] · [[Decoding and Sampling]] · [[Fine-Tuning and LoRA]] · [[RLHF and DPO]] · [[KV Cache]]
{: .nb-path}

## The guessing game

Cover the end of a sentence and guess the next word: "the cat sat on the ...". You would not name one word with certainty; you would spread your belief over *mat*, *floor*, *sofa*, ... A language model does exactly that, for every position in every document it reads, and it is graded on how much probability it gave to the word that actually came next.

The trick that makes this enough: the probability of a whole text factors into a product of these next-word guesses. So a model that is good at the guessing game is automatically a model of text, and it can *write* text by playing the game against itself, one token at a time.

## Text as a chain of next-token predictions

Text is a sequence of tokens $$x_1, \dots, x_T$$ from a vocabulary of size $$V$$ (see [[Tokenization]]). By the **chain rule of probability**, any joint distribution can be written exactly as

$$
p(x_1, \dots, x_T) = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_1, x_2) \cdots = \prod_{t=1}^{T} p(x_t \mid x_{<t}) .
$$

No assumption is made here: it is just the definition of conditional probability applied $$T - 1$$ times. All the modelling is in how we compute each factor. An *n-gram* model truncates the history to the last $$n - 1$$ tokens and counts; an [[RNN]] squeezes the history into a hidden state; a decoder-only [[Transformer]] looks at the whole prefix with causal [[Attention]].

## From a prefix to a distribution

At position $$t$$ the network turns the prefix into a vector $$h_t \in \mathbb{R}^d$$, multiplies by an output matrix to get one logit per vocabulary entry, and applies a [[Softmax]]:

$$
p_\theta(x_t = v \mid x_{<t}) = \operatorname{softmax}(W_{\text{out}}\, h_t)_v , \qquad W_{\text{out}} \in \mathbb{R}^{V \times d}.
$$

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["mat","floor","sofa","roof"],"logits":[2.5,1.6,1.2,-0.5],"temperature":1}'></div>
<figcaption>Try it: the last step of a language model for the prefix “the cat sat on the”, shrunk to four candidate tokens. The network only outputs logits; the softmax turns them into a distribution. If the true next token is “mat”, the training loss at this position is −log p(mat): raise its logit and the loss falls, but only by taking probability away from the others. (Keep T = 1 here; temperature belongs to decoding.)</figcaption>
</figure>

**What the gradient does.** Write $$z = W_{\text{out}} h_t$$ for the logits and $$\ell_t = -\log p_\theta(x_t \mid x_{<t})$$ for the loss at one position. Softmax and cross-entropy together have the simplest gradient there is (derived in [[Softmax]]):

$$
\frac{\partial \ell_t}{\partial z_v} = p_\theta(v \mid x_{<t}) - \mathbb{1}[v = x_t] .
$$

The true token's logit is pushed up by $$1 - p$$, and every other logit is pushed down by exactly the probability it received. In the widget's starting state the probabilities are 0.578 (mat), 0.235 (floor), 0.158 (sofa) and 0.029 (roof); if "mat" is correct, its logit gets a push of 0.422 upward, "floor" 0.235 downward, and so on. A confident correct prediction ($$p \to 1$$) produces almost no gradient; a confident wrong one produces the largest.

## The loss: next-token cross-entropy

Training maximizes the log-likelihood of the data ([[Maximum Likelihood Estimation]]), i.e. minimizes the average negative log-probability of each true next token:

$$
\mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}) .
$$

This is the [[Cross-Entropy]] between the data distribution and the model, measured in nats per token (bits if you use $$\log_2$$). Its floor is the entropy of language itself, not zero.

**What the loss can reach.** Let $$p^*$$ be the true distribution of the next token given the context. The expected loss at a position is the cross-entropy $$H(p^*, p_\theta) = -\sum_v p^*(v) \log p_\theta(v)$$. Add and subtract $$\sum_v p^*(v) \log p^*(v)$$:

$$
H(p^*, p_\theta) = -\sum_v p^*(v) \log p^*(v) + \sum_v p^*(v) \log \frac{p^*(v)}{p_\theta(v)}
$$

$$
= H(p^*) + \mathrm{KL}(p^* \,\lVert\, p_\theta) .
$$

The first term, the entropy of the text itself, does not depend on $$\theta$$. The second, the [[KL Divergence]], is at least 0 and equals 0 only when $$p_\theta = p^*$$. So minimizing the loss (maximum likelihood) is the same as minimizing the KL divergence from the true distribution, and the best possible loss is the entropy of language, not zero: "the cat sat on the ..." genuinely has several good continuations. This is also why a raw loss value says little on its own: you see entropy plus gap, and cannot tell how much of it is gap. For a sense of scale, Shannon (1951) used a guessing game in which a person predicts a text letter by letter. Given the previous 100 letters, the guesses put the entropy of printed English between 0.6 and 1.3 bits per letter. The best counting model in Figure 2 needs 2.41 bits per character, on a larger alphabet.

## Teacher forcing: every position in one pass

In **teacher forcing**, inputs are the sequence shifted right by one (with a start token), targets are the sequence itself (Figure 1). Because the causal mask stops position $$t$$ from seeing tokens after $$t$$, all $$T$$ predictions are computed in *one* parallel forward pass, always conditioning on the true prefix rather than on the model's own guesses.

<figure class="nb-fig">
<svg viewBox="0 0 600 270" width="600" role="img" aria-label="The sentence the cat sat on the mat unrolled into six next-token predictions: inputs shifted right by one, targets on top with the probability the model gives each">
<text class="ts" x="8" y="22">target</text><text class="ts" x="8" y="48">p(target)</text><text class="ts" x="8" y="66">−log p</text><text class="ts" x="8" y="232">input</text>
<rect class="fm" x="80" y="8" width="60" height="22" rx="4"/><text class="t tc" x="110" y="24">the</text>
<text class="t tc" x="110" y="48">0.20</text><text class="ts tc" x="110" y="66">1.61</text>
<rect class="f2" x="104" y="81.5" width="12" height="22.5"/>
<line class="ax" x1="110" y1="140" x2="110" y2="110"/><polygon class="f1" points="106,114 114,114 110,106"/>
<line class="ax" x1="110" y1="216" x2="110" y2="180"/><polygon class="f1" points="106,184 114,184 110,176"/>
<rect class="fb" x="80" y="216" width="60" height="24" rx="4"/><rect class="c1" x="80" y="216" width="60" height="24" rx="4"/><text class="t tc" x="110" y="233">‹bos›</text>
<rect class="fm" x="162" y="8" width="60" height="22" rx="4"/><text class="t tc" x="192" y="24">cat</text>
<text class="t tc" x="192" y="48">0.10</text><text class="ts tc" x="192" y="66">2.30</text>
<rect class="f2" x="186" y="71.8" width="12" height="32.2"/>
<line class="ax" x1="192" y1="140" x2="192" y2="110"/><polygon class="f1" points="188,114 196,114 192,106"/>
<line class="ax" x1="192" y1="216" x2="192" y2="180"/><polygon class="f1" points="188,184 196,184 192,176"/>
<rect class="fb" x="162" y="216" width="60" height="24" rx="4"/><rect class="c1" x="162" y="216" width="60" height="24" rx="4"/><text class="t tc" x="192" y="233">the</text>
<rect class="fm" x="244" y="8" width="60" height="22" rx="4"/><text class="t tc" x="274" y="24">sat</text>
<text class="t tc" x="274" y="48">0.40</text><text class="ts tc" x="274" y="66">0.92</text>
<rect class="f2" x="268" y="91.2" width="12" height="12.8"/>
<line class="ax" x1="274" y1="140" x2="274" y2="110"/><polygon class="f1" points="270,114 278,114 274,106"/>
<line class="ax" x1="274" y1="216" x2="274" y2="180"/><polygon class="f1" points="270,184 278,184 274,176"/>
<rect class="fb" x="244" y="216" width="60" height="24" rx="4"/><rect class="c1" x="244" y="216" width="60" height="24" rx="4"/><text class="t tc" x="274" y="233">cat</text>
<rect class="fm" x="326" y="8" width="60" height="22" rx="4"/><text class="t tc" x="356" y="24">on</text>
<text class="t tc" x="356" y="48">0.60</text><text class="ts tc" x="356" y="66">0.51</text>
<rect class="f2" x="350" y="96.8" width="12" height="7.2"/>
<line class="ax" x1="356" y1="140" x2="356" y2="110"/><polygon class="f1" points="352,114 360,114 356,106"/>
<line class="ax" x1="356" y1="216" x2="356" y2="180"/><polygon class="f1" points="352,184 360,184 356,176"/>
<rect class="fb" x="326" y="216" width="60" height="24" rx="4"/><rect class="c1" x="326" y="216" width="60" height="24" rx="4"/><text class="t tc" x="356" y="233">sat</text>
<rect class="fm" x="408" y="8" width="60" height="22" rx="4"/><text class="t tc" x="438" y="24">the</text>
<text class="t tc" x="438" y="48">0.70</text><text class="ts tc" x="438" y="66">0.36</text>
<rect class="f2" x="432" y="99.0" width="12" height="5.0"/>
<line class="ax" x1="438" y1="140" x2="438" y2="110"/><polygon class="f1" points="434,114 442,114 438,106"/>
<line class="ax" x1="438" y1="216" x2="438" y2="180"/><polygon class="f1" points="434,184 442,184 438,176"/>
<rect class="fb" x="408" y="216" width="60" height="24" rx="4"/><rect class="c1" x="408" y="216" width="60" height="24" rx="4"/><text class="t tc" x="438" y="233">on</text>
<rect class="fm" x="490" y="8" width="60" height="22" rx="4"/><text class="t tc" x="520" y="24">mat</text>
<text class="t tc" x="520" y="48">0.25</text><text class="ts tc" x="520" y="66">1.39</text>
<rect class="f2" x="514" y="84.6" width="12" height="19.4"/>
<line class="ax" x1="520" y1="140" x2="520" y2="110"/><polygon class="f1" points="516,114 524,114 520,106"/>
<line class="ax" x1="520" y1="216" x2="520" y2="180"/><polygon class="f1" points="516,184 524,184 520,176"/>
<rect class="fb" x="490" y="216" width="60" height="24" rx="4"/><rect class="c1" x="490" y="216" width="60" height="24" rx="4"/><text class="t tc" x="520" y="233">the</text>
<rect class="fm" x="74" y="140" width="482" height="36" rx="6"/><rect class="c3" x="74" y="140" width="482" height="36" rx="6"/>
<text class="t tc" x="315" y="163">causal Transformer: position t sees only inputs 1…t</text>
<text class="ts" x="80" y="262">loss = mean of the orange bars = 1.18 nats · perplexity = exp(1.18) ≈ 3.26</text>
</svg><figcaption>Figure 1. One training sequence gives six prediction problems at once. Inputs are the targets shifted right by one; the causal mask makes each position see only its prefix. Orange bars are the per-token losses −log p; their mean is the training loss.</figcaption>
</figure>

Two things follow from this set-up. First, the shift must be right: the logits computed at an input token are scored against the *next* token, and forgetting the shift trains a model to copy its input and reach a near-zero loss. Second, a low training loss does not guarantee good generation: the model is only ever trained on true prefixes, but at generation time it conditions on its *own* earlier choices, so errors can compound (this mismatch is called *exposure bias*), and the most likely sequence is often bland and repetitive.

## Perplexity: the loss as a number of choices

The **perplexity** is the exponential of the loss. Why that particular transformation? Follow the algebra, writing $$p_t = p_\theta(x_t \mid x_{<t})$$:

$$
\mathrm{PPL} = \exp(\mathcal{L}) = \exp\Big( -\frac{1}{T} \sum_{t=1}^{T} \log p_t \Big)
$$

$$
= \prod_{t=1}^{T} \exp\Big( -\frac{1}{T} \log p_t \Big) = \prod_{t=1}^{T} p_t^{-1/T}
$$

$$
= \Big( \prod_{t=1}^{T} p_t \Big)^{-1/T} .
$$

The last line is one over the *geometric mean* of the probabilities given to the true tokens. If the model gave every true token probability $$1/k$$, the geometric mean would be $$1/k$$ and the perplexity exactly $$k$$. So read it as "the model is as uncertain as if it were choosing uniformly among PPL tokens", an *effective branching factor*. A uniform model over $$V$$ tokens has $$\mathcal{L} = \log V$$ and $$\mathrm{PPL} = V$$; with GPT-2's $$V = 50{,}257$$ that is a loss of 10.82 nats, which is roughly where a freshly initialized model starts.

**Reading loss and perplexity together.** Losses of 1, 2 and 3 nats per token mean perplexities of 2.7, 7.4 and 20.1. Because $$\mathrm{PPL} = e^{\mathcal{L}}$$, an improvement of 0.1 nats always divides the perplexity by $$e^{0.1} \approx 1.105$$, about 10%, wherever you are on the curve. The base of the logarithm does not matter: a loss in bits, $$\mathcal{L}_2 = \mathcal{L} / \ln 2$$, gives the same perplexity as $$2^{\mathcal{L}_2}$$.

**Comparing across tokenizers: bits per byte.** Perplexities are *not* comparable across tokenizers. [[Tokenization]] decides what a "token" is: a tokenizer with longer tokens has fewer, harder predictions per sentence, so the same model quality gives a different per-token perplexity. The fix is to normalize by something tokenizer-free, such as the number of bytes of text. If a text of $$B$$ bytes is $$T$$ tokens long,

$$
\text{bits per byte} = \frac{T \cdot \mathcal{L}}{B \cdot \ln 2} .
$$

For example, a loss of 2.0 nats per token with about 4 bytes per token is $$2.0 / (4 \cdot 0.693) \approx 0.72$$ bits per byte.

## Scoring a sentence by hand

Score the sentence "the cat sat on the mat" (six tokens) under a model that gives these probabilities to the true next tokens (Figure 1):

| t | prefix | target | $$p_\theta(x_t \mid x_{<t})$$ | $$-\log p$$ |
|---|---|---|---|---|
| 1 | ‹bos› | the | 0.20 | 1.609 |
| 2 | the | cat | 0.10 | 2.303 |
| 3 | the cat | sat | 0.40 | 0.916 |
| 4 | the cat sat | on | 0.60 | 0.511 |
| 5 | ... sat on | the | 0.70 | 0.357 |
| 6 | ... on the | mat | 0.25 | 1.386 |

1. **Joint probability** (chain rule): $$0.20 \times 0.10 \times 0.40 \times 0.60 \times 0.70 \times 0.25 = 0.00084$$.
2. **Total negative log-likelihood**: $$1.609 + 2.303 + 0.916 + 0.511 + 0.357 + 1.386 = 7.082 = -\log 0.00084$$.
3. **Loss** (mean per token): $$7.082 / 6 = 1.180$$ nats.
4. **Perplexity**: $$e^{1.180} = 3.26$$. Check: the geometric mean of the six probabilities is $$0.00084^{1/6} = 0.307 = 1/3.26$$.

So on this sentence the model is about as unsure as a fair choice among 3.26 tokens, much better than the 50,257 of a uniform guess. Notice which tokens cost the most: "cat" after "the" (many nouns are possible) and the first token, while "the" after "sat on" is cheap. Function words are easy; content words carry the information.

The same quantities can be measured on a real model. Figure 2 uses the oldest language model there is: count how often each character follows each context of $$n - 1$$ characters in a million characters of Shakespeare, and predict from the counts.

<figure class="nb-fig">
<img src="/assets/img/notebook/language-models-char-ngrams.png" alt="Three panels on character n-gram language models trained on tiny-shakespeare. a: perplexity per character on a log axis against n from 1 to 8; on the training text (blue) it falls steadily from about 26 to 1.9, on held-out text (orange) it falls from 28 to a minimum of 5.31 at n = 5 and then rises again to 6.5 at n = 8. b: text sampled from the models with n = 2, 4, 6 and 8; the n = 2 sample is letter soup with short real words, n = 4 gives play formatting and mostly real words, n = 6 and n = 8 give grammatical-looking phrases such as 'Relate your peace shall not stay longer stay'. c: bar chart of the surprisal in bits of each character of the held-out line 'If you accept them, then their worth is great.' under the n = 5 model; spaces and the last letters of accept, worth and great cost little, the letters m, n and i that turn the into them, then and their cost about 4 bits each, and the first c of accept, the g of great and the final full stop cost 5.4 to 7.6 bits." loading="lazy">
<figcaption>Figure 2. Language models made by counting characters in Shakespeare; the n-gram model sees the last n − 1 characters. (a) Perplexity per character: more context helps on held-out text up to n = 5, then long contexts are too rare to count, while the score on the training text keeps improving. (b) Text sampled from each model: letter soup first, real words later. (c) The cost of each character: word endings are nearly free, the letters that decide the word are expensive. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: tiny-shakespeare (Karpathy, char-rnn, MIT licence; Shakespeare's plays, public domain). Figure drawn for this notebook.</span></figcaption>
</figure>

## Generating text, one token at a time

To write text (*autoregressive generation*), sample from the model's own predictions and feed them back:

1. start with a prompt $$x_{1:t}$$;
2. compute $$p_\theta(\cdot \mid x_{1:t})$$ and pick a token $$x_{t+1}$$ from it (greedily or by sampling, see [[Decoding and Sampling]]);
3. append it and repeat until an end-of-text token or a length limit.

Training is parallel over positions; generation is inherently sequential, one forward pass per new token. Caching the keys and values of the prefix ([[KV Cache]]) makes each step cheap.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A model gives the two true tokens of a short text probabilities 0.5 and 0.125. What are the loss per token and the perplexity?</summary>

The per-token losses are $$-\ln 0.5 = 0.693$$ and $$-\ln 0.125 = 2.079$$, so the loss is $$(0.693 + 2.079)/2 = 1.386$$ nats and the perplexity is $$e^{1.386} = 4$$. Check: the geometric mean of the probabilities is $$\sqrt{0.5 \times 0.125} = 0.25 = 1/4$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can even a perfect language model not reach a loss of zero on ordinary text?</summary>

The expected loss splits as $$H(p^*) + \mathrm{KL}(p^* \,\lVert\, p_\theta)$$. A perfect model removes the KL term, but the entropy of the text remains: many contexts genuinely allow several good continuations, and no model can know which one the writer chose (see [The loss: next-token cross-entropy](#the-loss-next-token-cross-entropy)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your new training script drives the loss on ordinary web text to almost zero within a few hundred steps. What bug should you suspect first?</summary>

A missing shift between inputs and targets. If the logits computed at an input token are scored against that same token instead of the next one, the model only has to copy the token it is looking at, which it learns almost at once. A loss far below the entropy of text is a sign of a bug, not of a great model.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Model A reaches a perplexity of 10 per token with about 4 bytes per token; model B reaches 20 per token with about 8 bytes per token. Which models the text better?</summary>

Compare bits per byte, which is $$\log_2 \mathrm{PPL}$$ divided by the bytes per token. A: $$3.32 / 4 = 0.83$$; B: $$4.32 / 8 = 0.54$$. Model B is better, despite its higher per-token perplexity, because each of its tokens covers twice as much text.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Training computes the predictions for all $$T$$ positions in one forward pass, but generating $$T$$ tokens takes $$T$$ passes. Why the difference?</summary>

In training the whole true sequence is known in advance, and the causal mask stops each position from seeing its future, so all predictions can run in parallel (teacher forcing). In generation, token $$t+1$$ depends on the token the model has just chosen at $$t$$, which does not exist until that step has run.

</details>

## Learn more

- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lectures on language models (n-grams, RNN LMs, perplexity) and on Transformers.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): "makemore" (bigram to MLP character models, with the loss and sampling loop) and "Let's build GPT".
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): assignment 1 builds the tokenizer, Transformer LM, cross-entropy loss and training loop yourself.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 10 (sequence modeling) for RNN language models and teacher forcing.
- [GPT-3 paper (Brown et al., 2020)](https://arxiv.org/abs/2005.14165): what plain next-token prediction can do at scale.
- [Shannon, Prediction and Entropy of Printed English (1951)](https://archive.org/details/bstj30-1-50): the guessing game, used to estimate the entropy of English.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Character n-gram language models on tiny-shakespeare: 1.00 million characters (65 distinct symbols) to count, the last 112 thousand held out. Each model predicts the next character from the previous n − 1, with counts smoothed by Witten–Bell interpolation so that unseen continuations keep some probability.

(a) Perplexity per character. A unigram model is as unsure as a choice among 28 characters; three characters of context bring that down to 5.9. On held-out text the best is n = 5 at 5.31 (1.67 nats, 2.41 bits per character); longer contexts are seen too rarely to count reliably (there are already 559,503 distinct 8-grams), so held-out perplexity rises again while perplexity on the training text keeps falling to 1.9, the counting version of overfitting.

(b) Generating by sampling from p(x\_t \| x\_<t) and feeding the result back. Short contexts give letter soup; longer ones give the play's layout, real words and locally grammatical phrases, with no sense beyond a few words.

(c) The loss is an average of very unequal terms. Under the n = 5 model, spaces and the last letters of "accept", "worth" and "great" cost little, because the word is already settled. The bits go to the letters that decide between words: about 4 each for the m, n and i that turn "the" into "them", "then" and "their", 5.4 for the g of "great" and 6.3 for the first c of "accept". The final full stop costs 7.6. As in the sentence worked by hand above, the information sits where the text is least predictable.

</div>
