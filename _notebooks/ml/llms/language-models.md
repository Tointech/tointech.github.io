---
title: Language Models
updated: 2027-01-02
order: 1
tags: [llms, nlp]
aliases: [Language Model, Next-Token Prediction, Perplexity]
---

> **Why it matters.** A language model assigns a probability to every possible piece of text, and it does so by repeatedly predicting the next token. A token is a piece of text, usually a word or a part of a word. Trained this way on enough text, it can be used for autocomplete, translation, code generation and chat assistants. Every other note in this chapter is about how to train, shape or use such a model.

**Builds on:** [[Random Variables and Distributions]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]] · [[Softmax]] · [[Embeddings]] · [[RNN]] · [[Transformer]]<br>**Leads to:** [[Tokenization]] · [[Pretraining and Scaling Laws]] · [[Decoding and Sampling]] · [[Fine-Tuning and LoRA]] · [[RLHF and DPO]] · [[KV Cache]] · [[Choosing an Open Model]]
{: .nb-path}

## The guessing game

Cover the end of a sentence and guess the next word: "the cat sat on the ...". You would not name one word with certainty; you would spread your belief over *mat*, *floor*, *sofa*, ... A language model does exactly that, for every position in every document it reads, and it is graded on how much probability it gave to the word that actually came next. If the next word was *mat* and the model had given *mat* a probability of 0.25, it is graded on that 0.25.

Guessing the next word is enough to get the probability of a whole text, because the guesses multiply. If the model gives "the" a probability of 0.20 as the first word, and "cat" a probability of 0.10 after "the", then the text "the cat" has probability $$0.20 \times 0.10 = 0.02$$. The model can also *write*: it picks a next token from its own guesses, adds it to the text, and guesses again.

## Text as a chain of next-token predictions

Write a text as a sequence of tokens $$x_1, \dots, x_T$$: $$x_1$$ is the first token and $$T$$ is how many there are. Each token comes from a fixed list, the **vocabulary**, which has $$V$$ entries (see [[Tokenization]]). The probability of the whole sequence, $$p(x_1, \dots, x_T)$$, is called the **joint probability** of its tokens. By the **chain rule of probability** it can always be written exactly as

$$
p(x_1, \dots, x_T) = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_1, x_2) \cdots = \prod_{t=1}^{T} p(x_t \mid x_{<t}) .
$$

The bar $$\mid$$ means "given". $$x_{<t}$$ stands for all tokens before position $$t$$, called the **prefix** (for $$t = 1$$ it is empty). $$\prod$$ multiplies the factors for $$t = 1, 2, \dots, T$$. No assumption is made here. The definition of conditional probability says $$p(x_1, x_2) = p(x_1)\, p(x_2 \mid x_1)$$, and using it again for each further token, $$T - 1$$ times in all, gives the formula.

Language models differ in how they compute each factor $$p(x_t \mid x_{<t})$$:

- An **n-gram model** looks only at the last $$n - 1$$ tokens. It counts how often each token followed them in a large text.
- An [[RNN]] (recurrent neural network) reads the prefix token by token and compresses it into one vector, the hidden state.
- A decoder-only [[Transformer]] looks back at every token of the prefix. Its [[Attention]] is **causal**, which means that a position can use earlier tokens but never later ones.

## From a prefix to a distribution

In a neural language model (an RNN or a Transformer), the computation for position $$t$$ ends with three steps. First, the network has turned the prefix into a vector $$h_t$$ with $$d$$ numbers. Second, it multiplies $$h_t$$ by an output matrix $$W_{\text{out}}$$ with one row per vocabulary entry. The result is one score per entry, called a **logit**. Third, a [[Softmax]] turns the $$V$$ logits into positive numbers that add up to 1:

$$
p_\theta(x_t = v \mid x_{<t}) = \operatorname{softmax}(W_{\text{out}}\, h_t)_v , \qquad W_{\text{out}} \in \mathbb{R}^{V \times d}.
$$

Here $$v$$ is one vocabulary entry, such as "mat", and $$\operatorname{softmax}(\cdot)_v$$ is the softmax output for that entry. $$\theta$$ stands for all the parameters of the network, including $$W_{\text{out}}$$, and $$p_\theta$$ is the probability that the network with these parameters gives.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["mat","floor","sofa","roof"],"logits":[2.5,1.6,1.2,-0.5],"temperature":1}'></div>
<figcaption>Try it: the last step of a language model for the prefix “the cat sat on the”, shrunk to four candidate tokens. The network only outputs logits; the softmax turns them into a distribution. If the true next token is “mat”, the training loss at this position is −log p(mat): raise its logit and the loss falls, but only by taking probability away from the others. (The slider T is the temperature, a setting used when generating text, not the text length T above. Keep it at 1 here.)</figcaption>
</figure>

**What the gradient does.** Write $$z = W_{\text{out}} h_t$$ for the vector of logits. The loss at one position is $$\ell_t = -\log p_\theta(x_t \mid x_{<t})$$, where $$x_t$$ is the token that really came next. ($$\log$$ is the natural logarithm in this note.) The loss is 0 if the model gave that token probability 1, and it grows as the probability falls. Its derivative with respect to the logit of entry $$v$$ is a simple difference (derived in [[Softmax]]):

$$
\frac{\partial \ell_t}{\partial z_v} = p_\theta(v \mid x_{<t}) - \mathbb{1}[v = x_t] .
$$

$$\mathbb{1}[v = x_t]$$ is 1 if $$v$$ is the true next token and 0 otherwise. Training moves each logit against its derivative. So the true token's logit is pushed up, in proportion to $$1 - p$$ where $$p$$ is the probability it received, and every other logit is pushed down in proportion to the probability it received.

In the widget's starting state the probabilities are 0.578 (mat), 0.235 (floor), 0.158 (sofa) and 0.029 (roof). If "mat" is correct, its derivative is $$0.578 - 1 = -0.422$$, so its logit is pushed up with strength 0.422. The other three are pushed down with strengths 0.235, 0.158 and 0.029, which also add up to 0.422. If the model had given "mat" a probability near 1, all four pushes would be near 0. If it had given "mat" a probability near 0, the upward push would be near 1, the largest possible.

## The next-token loss

Training looks for the parameters that give the training text the highest probability ([[Maximum Likelihood Estimation]]). That probability is a product of $$T$$ factors. Its logarithm is the sum of their logarithms, and with a minus sign, "as high as possible" becomes "as low as possible". Dividing by $$T$$ gives the average loss per token:

$$
\mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}) .
$$

This is the [[Cross-Entropy]] between the text and the model: the average cost of predicting real text with the model's probabilities. With the natural logarithm its unit is called the **nat**; with $$\log_2$$ it is the bit, and 1 nat is $$1 / \ln 2 \approx 1.44$$ bits.

**What the loss can reach.** Even a perfect model cannot bring this loss to zero, because text is not fully predictable: "the cat sat on the ..." has several good continuations. Suppose that after some prefix the true next token is A 50% of the time, B 30% and C 20%. Here is the average loss of three models at that position:

| Model's probabilities for A, B, C | Average loss (nats) | Above the best possible |
|---|---|---|
| 0.5, 0.3, 0.2 | 1.030 | 0 |
| 0.4, 0.4, 0.2 | 1.055 | 0.025 |
| 0.8, 0.1, 0.1 | 1.263 | 0.233 |

Each average weighs the loss for A, B and C by how often that token really comes. For the first model the three losses are $$-\ln 0.5 = 0.693$$, $$-\ln 0.3 = 1.204$$ and $$-\ln 0.2 = 1.609$$, so the average is $$0.5 \cdot 0.693 + 0.3 \cdot 1.204 + 0.2 \cdot 1.609 = 1.030$$. The third model has losses 0.223, 2.303 and 2.303, with average $$0.5 \cdot 0.223 + 0.3 \cdot 2.303 + 0.2 \cdot 2.303 = 1.263$$.

The first model knows the true probabilities exactly and still pays 1.030. This is the [[Entropy|entropy]] of the next token. The other two pay the same 1.030 plus something extra for being wrong about the probabilities.

The loss splits this way in general. Let $$p^*$$ be the true distribution of the next token given the context. The expected loss at a position is the cross-entropy $$H(p^*, p_\theta) = -\sum_v p^*(v) \log p_\theta(v)$$. The sum runs over all vocabulary entries $$v$$; it is the calculation we just did for A, B and C. Now add and subtract $$\sum_v p^*(v) \log p^*(v)$$, and use $$\log a - \log b = \log \frac{a}{b}$$ to combine two of the three sums:

$$
H(p^*, p_\theta) = -\sum_v p^*(v) \log p^*(v) + \sum_v p^*(v) \log \frac{p^*(v)}{p_\theta(v)}
$$

$$
= H(p^*) + \mathrm{KL}(p^* \,\lVert\, p_\theta) .
$$

- The first term is the entropy of the text itself. It does not depend on $$\theta$$, so training cannot reduce it.
- The second term is the [[KL Divergence]], the extra cost in the table. It is at least 0 and equals 0 only when $$p_\theta = p^*$$.

So minimizing the loss is the same as minimizing the KL divergence from the true distribution, and the best possible loss is the entropy of language, not zero. This is also why a raw loss value says little on its own: you see only the sum of the two terms, and cannot tell how much of it a better model could still remove.

For a sense of scale, Shannon (1951) used a guessing game in which a person predicts a text letter by letter. Given the previous 100 letters, the guesses put the entropy of printed English between 0.6 and 1.3 bits per letter. The best of the simple counting models in Figure 2 needs 2.41 bits per character. It sees only the previous 4 characters, and it must also predict capitals, punctuation and line breaks (65 different characters), so the two numbers are only roughly comparable.

## Teacher forcing

During training the model always sees the real text before each position, even where it would have guessed something else. This is called **teacher forcing**. In practice the targets are the sequence itself, "the cat sat on the mat", and the inputs are the same sequence shifted right by one place, with a special start token ‹bos› ("beginning of sequence") in front: "‹bos› the cat sat on the" (Figure 1). The Transformer's causal mask stops position $$t$$ from seeing later inputs. So all $$T$$ predictions can be computed at the same time, in *one* run through the network (a forward pass), and no position can look up its answer.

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

Two things follow from this set-up. First, the shift must be right: the logits computed at an input token are scored against the *next* token, and forgetting the shift trains a model to copy its input and reach a near-zero loss. Second, a low training loss does not guarantee good generation: the model is only ever trained on true prefixes, but at generation time it conditions on its *own* earlier choices, so one odd choice gives it a prefix unlike anything it was trained on, and the next choice can become worse. This mismatch between training and generation is called *exposure bias*. Which token to pick from the predicted probabilities is a separate question, covered in [[Decoding and Sampling]].

## Perplexity

A loss in nats is hard to picture. The **perplexity** turns it into a number of choices. It is the exponential of the loss.

Suppose a model gives two true tokens the probabilities 0.5 and 0.02. The losses are $$-\ln 0.5 = 0.693$$ and $$-\ln 0.02 = 3.912$$, the mean is 2.303, and the perplexity is $$e^{2.303} = 10$$. A model that always chooses evenly among 10 tokens gives every true token probability 0.1, and its loss is also $$-\ln 0.1 = 2.303$$. So a perplexity of 10 means "as unsure, on average, as an even choice among 10 tokens".

To see why this works for any text, write $$p_t = p_\theta(x_t \mid x_{<t})$$ and expand the exponential. The exponential of a sum is a product, and $$\exp(-\frac{1}{T} \log p_t)$$ is $$p_t$$ to the power $$-\frac{1}{T}$$:

$$
\mathrm{PPL} = \exp(\mathcal{L}) = \exp\Big( -\frac{1}{T} \sum_{t=1}^{T} \log p_t \Big)
$$

$$
= \prod_{t=1}^{T} \exp\Big( -\frac{1}{T} \log p_t \Big) = \prod_{t=1}^{T} p_t^{-1/T}
$$

$$
= \Big( \prod_{t=1}^{T} p_t \Big)^{-1/T} .
$$

The last line is one over the *geometric mean* of the probabilities given to the true tokens (multiply the $$T$$ probabilities, then take the $$T$$-th root). If the model gave every true token probability $$1/k$$, the geometric mean would be $$1/k$$ and the perplexity exactly $$k$$. So read it as "the model is as uncertain as if it were choosing uniformly among PPL tokens". A uniform model gives each of the $$V$$ vocabulary tokens probability $$1/V$$, so it has $$\mathcal{L} = \log V$$ and $$\mathrm{PPL} = V$$. For GPT-2, a language model released by OpenAI in 2019, $$V = 50{,}257$$ and this loss is $$\ln 50{,}257 = 10.82$$ nats. Training starts at roughly this value, because with small random weights all logits are close together and the softmax is almost uniform.

**Reading loss and perplexity together.** Losses of 1, 2 and 3 nats per token mean perplexities of $$e^1 = 2.7$$, $$e^2 = 7.4$$ and $$e^3 = 20.1$$. An improvement of 0.1 nats always divides the perplexity by $$e^{0.1} \approx 1.105$$, which lowers it by about 10%, whatever the loss was before. The base of the logarithm does not matter: a loss in bits, $$\mathcal{L}_2 = \mathcal{L} / \ln 2$$, gives the same perplexity as $$2^{\mathcal{L}_2}$$.

**Comparing across tokenizers: bits per byte.** Perplexities are *not* comparable across tokenizers. [[Tokenization]] decides what a "token" is: a tokenizer with longer tokens has fewer, harder predictions per sentence, so the same model quality gives a different per-token perplexity. The fix is to normalize by something tokenizer-free, such as the number of bytes of text (in a computer, one English letter takes one byte). If a text of $$B$$ bytes is $$T$$ tokens long, its total loss is $$T \cdot \mathcal{L}$$ nats. Dividing by $$\ln 2$$ turns nats into bits, and dividing by $$B$$ gives the cost per byte:

$$
\text{bits per byte} = \frac{T \cdot \mathcal{L}}{B \cdot \ln 2} .
$$

For example, a loss of 2.0 nats per token with about 4 bytes per token ($$B / T = 4$$) is $$2.0 / (4 \cdot 0.693) \approx 0.72$$ bits per byte.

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

So on this sentence the model is about as unsure as a fair choice among 3.26 tokens, much better than the 50,257 of a uniform guess. Notice which tokens cost the most: "cat" after "the" (2.303, because many nouns are possible) and the first token (1.609, because there is no text before it). "the" after "sat on" costs only 0.357. Small grammar words such as "the" and "on" are usually easier to predict than nouns and verbs, which say what the sentence is about.

The loss and the perplexity can be measured on a real model in the same way. Figure 2 uses n-gram models whose tokens are single characters: count how often each character follows each context of $$n - 1$$ characters in a million characters of Shakespeare, and predict from the counts.

<figure class="nb-fig">
<img src="/assets/img/notebook/language-models-char-ngrams.png" alt="Three panels on character n-gram language models trained on tiny-shakespeare. a: perplexity per character on a log axis against n from 1 to 8; on the training text (blue) it falls steadily from about 26 to 1.9, on held-out text (orange) it falls from 28 to a minimum of 5.31 at n = 5 and then rises again to 6.5 at n = 8. b: text sampled from the models with n = 2, 4, 6 and 8; the n = 2 sample is letter soup with short real words, n = 4 gives play formatting and mostly real words, n = 6 and n = 8 give grammatical-looking phrases such as 'Relate your peace shall not stay longer stay'. c: bar chart of the surprisal in bits of each character of the held-out line 'If you accept them, then their worth is great.' under the n = 5 model; spaces and the last letters of accept, worth and great cost little, the letters m, n and i that turn the into them, then and their cost about 4 bits each, and the first c of accept, the g of great and the final full stop cost 5.4 to 7.6 bits." loading="lazy">
<figcaption>Figure 2. Language models made by counting characters in Shakespeare; the n-gram model sees the last n − 1 characters. (a) Perplexity per character: on held-out text (text not used for counting) more context lowers the perplexity up to n = 5. After that, most long contexts were seen too few times for reliable counts, and it rises again. On the training text it keeps falling. (b) Text sampled from each model: letter soup first, real words later. (c) The cost of each character, −log₂ p in bits: word endings cost little, and the letters that decide which word it is cost the most. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: tiny-shakespeare (Karpathy, char-rnn, MIT licence; Shakespeare's plays, public domain). Figure drawn for this notebook.</span></figcaption>
</figure>

## Generating text, one token at a time

To write text (*autoregressive generation*), sample from the model's own predictions and feed them back:

1. start with a prompt, the text to be continued: $$x_{1:t}$$, short for the tokens $$x_1, \dots, x_t$$;
2. compute $$p_\theta(\cdot \mid x_{1:t})$$, the probabilities of all possible next tokens, and pick one token $$x_{t+1}$$: either the most probable one (*greedy*) or a random one drawn with these probabilities (*sampling*, see [[Decoding and Sampling]]);
3. append it and repeat, until the model picks a special end-of-text token or the text reaches a length limit.

In training, all positions are computed at once, because the whole text is already known. Generation cannot do this: each new token depends on the one before, so it needs one forward pass per new token. To avoid recomputing the whole prefix every time, the model stores the attention keys and values of earlier tokens and reuses them ([[KV Cache]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A model gives the two true tokens of a short text probabilities 0.5 and 0.125. What are the loss per token and the perplexity?</summary>

The per-token losses are $$-\ln 0.5 = 0.693$$ and $$-\ln 0.125 = 2.079$$, so the loss is $$(0.693 + 2.079)/2 = 1.386$$ nats and the perplexity is $$e^{1.386} = 4$$. Check: the geometric mean of the probabilities is $$\sqrt{0.5 \times 0.125} = 0.25 = 1/4$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your new training script drives the loss on ordinary web text to almost zero within a few hundred steps. What bug should you suspect first?</summary>

A missing shift between inputs and targets. If the logits computed at an input token are scored against that same token instead of the next one, the model only has to copy the token it is looking at, which it learns almost at once. A loss far below the entropy of text is a sign of a bug, not of a great model.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Model A reaches a perplexity of 10 per token with about 4 bytes per token; model B reaches 20 per token with about 8 bytes per token. Which models the text better?</summary>

Compare bits per byte. The loss in bits per token is $$\log_2 \mathrm{PPL}$$, because the perplexity is 2 to the power of that loss. Divide it by the bytes per token. A: $$\log_2 10 = 3.32$$ and $$3.32 / 4 = 0.83$$. B: $$\log_2 20 = 4.32$$ and $$4.32 / 8 = 0.54$$. Model B is better, despite its higher per-token perplexity, because each of its tokens covers twice as much text.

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

(a) Perplexity per character. On held-out text, a unigram model (n = 1), which sees no context and only knows how common each character is, is as unsure as a choice among 28 characters. Three characters of context (n = 4) bring that down to 5.9. On held-out text the best is n = 5 at 5.31 (1.67 nats, 2.41 bits per character); longer contexts are seen too rarely to count reliably (there are already 559,503 distinct 8-grams), so held-out perplexity rises again while perplexity on the training text keeps falling to 1.9, the counting version of overfitting.

(c) The loss is an average of very unequal terms. Under the n = 5 model, spaces and the last letters of "accept", "worth" and "great" cost little, because the word is already settled. The bits go to the letters that decide between words: about 4 each for the m, n and i that turn "the" into "them", "then" and "their", 5.4 for the g of "great" and 6.3 for the first c of "accept". The final full stop costs 7.6. As in the sentence worked by hand above, the information sits where the text is least predictable.

</div>
