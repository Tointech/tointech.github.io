---
title: Entropy
status: leaf
updated: 2026-12-05
order: 1
tags: [information-theory]
---
> **Why it matters.** Entropy measures how uncertain a distribution is — how surprised you expect to be by the outcome. It is the yardstick behind the cross-entropy loss used to train classifiers and language models, the information gain used to grow decision trees, and the entropy bonus that keeps reinforcement-learning policies exploring.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]]<br>**Leads to:** [[Cross-Entropy and KL Divergence]] · [[Mutual Information]] · [[Decision Trees and Ensembles]] · [[Language Models]]
{: .nb-path}

## Intuition
Think of **surprise**. If an event was certain, seeing it tells you nothing (surprise 0). If it had probability 1/2, seeing it is like learning one yes/no answer — **1 bit**. Probability 1/4 is like two yes/no answers — 2 bits. In general an outcome of probability $$p$$ carries $$-\log_2 p$$ bits of surprise.

**Entropy is the average surprise.** A fair coin is maximally unpredictable (1 bit per flip). A coin that lands heads 90% of the time is boring: you are rarely surprised, so its entropy is low (0.47 bits). A two-headed coin has entropy 0.

Another reading: entropy is the smallest average number of yes/no questions (bits) needed to encode outcomes from the distribution.

## The idea
For a discrete random variable with distribution $$p$$:

$$
H(p) = -\sum_x p(x) \log p(x) = \mathbb{E}_{x \sim p}\big[ -\log p(x) \big].
$$

- With $$\log_2$$ the unit is **bits**; with the natural log it is **nats** ($$1 \text{ bit} = \ln 2 \approx 0.693$$ nats). ML code uses nats.
- Convention: $$0 \log 0 = 0$$ (impossible outcomes contribute nothing).
- $$H(p) \ge 0$$, with equality only when one outcome is certain.
- For $$K$$ outcomes, $$H(p) \le \log K$$, with equality only for the uniform distribution — "most uncertain" means "all outcomes equally likely".
- For independent variables, entropies add: $$H(X, Y) = H(X) + H(Y)$$.

For a coin with $$P(\text{heads}) = p$$, the **binary entropy** is

$$
H(p) = -p \log_2 p - (1 - p) \log_2 (1 - p).
$$

<figure class="nb-fig">
<svg viewBox="0 0 520 255" width="520" role="img" aria-label="Binary entropy H(p) of a coin, zero at p=0 and p=1, maximum 1 bit at p=0.5">
<line class="ax" x1="60" y1="210" x2="413.6" y2="210"/>
<line class="ax" x1="60" y1="210" x2="60" y2="19.6"/>
<text class="ts tc" x="60" y="226">0</text>
<text class="ts tc" x="230" y="226">0.5</text>
<text class="ts tc" x="366" y="226">0.9</text>
<text class="ts tc" x="400" y="226">1</text>
<line class="ax" x1="56" y1="125" x2="60" y2="125"/>
<text class="ts" x="52" y="129" text-anchor="end">0.5</text>
<line class="ax" x1="56" y1="40" x2="60" y2="40"/>
<text class="ts" x="52" y="44" text-anchor="end">1</text>
<line class="grid" x1="60" y1="40" x2="400" y2="40"/>
<path class="c1 thick" d="M60,210 L63.4,196.3 L66.8,186 L70.2,177 L73.6,168.8 L77,161.3 L80.4,154.3 L83.8,147.8 L87.2,141.6 L90.6,135.8 L94,130.3 L97.4,125 L100.8,120 L104.2,115.2 L107.6,110.7 L111,106.3 L114.4,102.2 L117.8,98.2 L121.2,94.4 L124.6,90.7 L128,87.3 L131.4,83.9 L134.8,80.8 L138.2,77.7 L141.6,74.8 L145,72.1 L148.4,69.5 L151.8,67 L155.2,64.6 L158.6,62.3 L162,60.2 L165.4,58.2 L168.8,56.3 L172.2,54.5 L175.6,52.8 L179,51.2 L182.4,49.7 L185.8,48.4 L189.2,47.1 L192.6,46 L196,44.9 L199.4,44 L202.8,43.2 L206.2,42.4 L209.6,41.8 L213,41.2 L216.4,40.8 L219.8,40.4 L223.2,40.2 L226.6,40 L230,40 L233.4,40 L236.8,40.2 L240.2,40.4 L243.6,40.8 L247,41.2 L250.4,41.8 L253.8,42.4 L257.2,43.2 L260.6,44 L264,44.9 L267.4,46 L270.8,47.1 L274.2,48.4 L277.6,49.7 L281,51.2 L284.4,52.8 L287.8,54.5 L291.2,56.3 L294.6,58.2 L298,60.2 L301.4,62.3 L304.8,64.6 L308.2,67 L311.6,69.5 L315,72.1 L318.4,74.8 L321.8,77.7 L325.2,80.8 L328.6,83.9 L332,87.3 L335.4,90.7 L338.8,94.4 L342.2,98.2 L345.6,102.2 L349,106.3 L352.4,110.7 L355.8,115.2 L359.2,120 L362.6,125 L366,130.3 L369.4,135.8 L372.8,141.6 L376.2,147.8 L379.6,154.3 L383,161.3 L386.4,168.8 L389.8,177 L393.2,186 L396.6,196.3 L400,210"/>
<circle class="f2" cx="230" cy="40" r="5"/>
<text class="f2" x="230" y="30" font-size="12" text-anchor="middle">fair coin: 1 bit</text>
<line class="cm dash" x1="366" y1="210" x2="366" y2="130.3"/>
<circle class="f3" cx="366" cy="130.3" r="5"/>
<text class="f3" x="376" y="122.3" font-size="12" text-anchor="start">p = 0.9: 0.47 bits</text>
<text class="ts" x="66" y="202">certain: 0</text>
<text class="ts tc" x="230" y="244">p = P(heads)</text>
<text class="ts" x="20" y="125" transform="rotate(-90 20 125)" text-anchor="middle">H(p) in bits</text>
</svg>
<figcaption>Figure 1. Binary entropy of a coin. It is 0 when the outcome is certain (p = 0 or 1), peaks at 1 bit for a fair coin, and is symmetric: p = 0.9 and p = 0.1 are equally predictable (0.47 bits).</figcaption>
</figure>

## Worked example
1. **Fair coin:** $$H = -\tfrac12 \log_2 \tfrac12 - \tfrac12 \log_2 \tfrac12 = \tfrac12 + \tfrac12 = 1$$ bit.
2. **Biased coin, $$p = 0.9$$:** $$H = -0.9 \log_2 0.9 - 0.1 \log_2 0.1 \approx 0.9 \cdot 0.152 + 0.1 \cdot 3.322 \approx 0.137 + 0.332 = 0.469$$ bits.
3. **Fair die:** $$H = \log_2 6 \approx 2.585$$ bits ($$= \ln 6 \approx 1.792$$ nats).
4. **Three outcomes with probabilities $$(\tfrac12, \tfrac14, \tfrac14)$$:** $$H = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac14 \cdot 2 = 1.5$$ bits. A code that achieves this: A → `0`, B → `10`, C → `11`. Average length $$= 0.5 \cdot 1 + 0.25 \cdot 2 + 0.25 \cdot 2 = 1.5$$ bits — no code can do better on average.
5. **A classifier's output** $$(0.7, 0.2, 0.1)$$ has entropy $$\approx 0.80$$ nats ($$1.16$$ bits), against a maximum of $$\ln 3 \approx 1.10$$ nats for 3 classes: fairly confident, not certain.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["A","B","C"],"logits":[-0.357,-1.609,-2.303],"temperature":1}'></div>
<figcaption>Try it: the logits are the logs of the classifier output in example 5, so at T = 1 the bars read (0.7, 0.2, 0.1) with entropy about 0.80 nats (1.16 bits). Raise the temperature and the entropy climbs toward its maximum ln 3 ≈ 1.10 nats (1.58 bits), the uniform distribution; lower it toward 0 and the entropy drops to 0 as one outcome becomes certain.</figcaption>
</figure>

## Where it shows up
- [[Cross-Entropy and KL Divergence]]: cross-entropy is the average surprise when you *expect* one distribution but data come from another; entropy is its lower bound.
- [[Decision Trees and Ensembles]]: a split is chosen to maximize information gain, the drop in label entropy after the split.
- [[Language Models]]: the loss per token is measured in nats (or bits); perplexity $$= e^{\text{loss}}$$ is the "effective number of choices" per token.
- [[Policy Gradients]] often add an entropy bonus so the policy does not become deterministic too early.
- [[Softmax]] with a temperature: high temperature → high-entropy (flatter) output distribution, low temperature → low entropy.

## Pitfalls
- **Bits vs. nats.** Losses in PyTorch use natural logs; information-theory books often use bits. Divide nats by $$\ln 2$$ to get bits.
- **Continuous variables** have *differential* entropy $$-\int p \log p$$, which can be negative and changes if you rescale $$x$$ — it is not "number of bits".
- **Entropy ignores what the outcomes are.** It only sees the probabilities: relabeling outcomes does not change it.

## Learn more
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.13 (Information Theory) — self-information, Shannon entropy, KL divergence.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, chapter 6 (Information theory), section on entropy.
- [Deep Learning: Foundations and Concepts (Bishop & Bishop)](https://www.bishopbook.com/): chapter 2 (Probabilities), the section on information theory.
