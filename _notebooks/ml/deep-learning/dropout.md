---
title: Dropout
status: seed
updated: 2026-12-05
order: 6
tags: [deep-learning, regularization]
---
> **Why it matters.** Big networks memorise small datasets. Dropout is a startlingly simple fix: during training, switch off a random half (or tenth) of the units at every step, so no unit can rely on any particular other one. It was a key ingredient of the early deep learning successes and is still used in many fine-tuning recipes.

**Builds on:** [[Regularization]] · [[Overfitting and Generalization]] · [[Expectation and Variance]] · [[Neural Networks]]<br>**Leads to:** [[CNN]] · [[Transformer]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- The rule: during training multiply each activation by an independent mask $$m_i \sim \mathrm{Bernoulli}(1 - p)$$; at test time use every unit.
- Inverted dropout: scale the kept units by $$1/(1 - p)$$ during training so the [[Expectation]] of each activation is unchanged and inference needs no correction.
- Why it regularizes: an implicit average over $$2^n$$ thinned subnetworks, and noise that prevents co-adaptation; the link to L2 [[Regularization]] for linear models.
- Worked example idea: activations $$(2, 4, 6, 8)$$, $$p = 0.5$$, mask $$(1, 0, 1, 0)$$ gives $$(4, 0, 12, 0)$$; averaged over all masks each entry keeps its original value.
- In practice: dropout on attention weights and MLP outputs in the [[Transformer]]; large pretraining runs often set $$p = 0$$ because one pass over huge data barely overfits.
- Figure idea: the same MLP drawn twice with different units crossed out.

## Learn more
- [Deep Learning book](https://www.deeplearningbook.org/): ch. 7 (Regularization for Deep Learning), section 7.12 on dropout and the ensemble view.
- [CS231n course notes](https://cs231n.github.io/): "Neural Networks Part 2", the regularization section on (inverted) dropout.
- [Dive into Deep Learning](https://d2l.ai/): the Multilayer Perceptrons chapter, section on dropout, with code.
