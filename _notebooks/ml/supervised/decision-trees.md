---
title: Decision Trees and Ensembles
status: seed
updated: 2026-12-05
order: 6
tags: [supervised]
aliases: [Decision Trees, Random Forests]
---
> **Why it matters.** Trees split the input space with simple yes/no questions, handle mixed feature types without scaling, and are easy to read. Averaged (random forests) or added up (gradient boosting), they remain the strongest off-the-shelf models for tabular data.

**Builds on:** [[Entropy]] · [[Overfitting and Generalization]] · [[Loss Functions]]<br>**Leads to:** [[Gradient Descent]] · [[Neural Networks]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- A tree as recursive axis-aligned splits; prediction = majority class or mean of the leaf.
- Choosing a split: impurity decrease with Gini or [[Entropy]] (information gain); worked example on a tiny table.
- Figure: a depth-2 tree next to the rectangles it carves in a 2D feature space.
- Overfitting: deep trees have high variance; pruning, max depth, min leaf size.
- Bagging and random forests: average many decorrelated trees to cut variance.
- Boosting: fit each new tree to the residuals (negative gradient) of the current ensemble, as gradient descent in function space.

## Learn more
- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 8 "Tree-Based Methods" (trees, bagging, random forests, boosting).
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/), ch. 10 "Boosting and Additive Trees" and ch. 15 "Random Forests".
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): the tree-based and ensemble methods section.
